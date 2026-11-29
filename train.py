"""Train the disparity backbone (stage 1) or joint CrossDD model (stage 2)."""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
from crossdd.model import CrossDD
from crossdd.checkpoints import load_weights
from crossdd.data.qpd import QPD
from crossdd.data.dp5k import DP5KDataset
from crossdd import losses_qpd, losses_dp5k

def prepare_batch(batch,dataset,device='cuda'):
    if dataset == 'qpd':
        center = batch['center'].to(device)/255.0*2-1
        views = batch['lrtb_list'].to(device)/255.0*2-1
        lr = torch.cat([views[:,0],views[:,1]],dim=0).contiguous()
        return center,lr,batch['disp'].to(device),batch['disp_valid'].to(device).squeeze(1),batch['AiF'].to(device)/255.0
    return (batch['center'].to(device),torch.cat([batch['left'],batch['right']],dim=0).to(device),
        batch['disparity'].to(device),batch['mask'].to(device),batch['clear'].to(device))

def joint_loss(outputs,disparity,valid,sharp,dataset,stage):
    losses = losses_qpd if dataset=='qpd' else losses_dp5k
    coarse,_,refined,images = outputs
    loss,metrics = losses.sequence_loss(coarse,disparity,valid)
    if stage == 2:
        refined_loss,_ = losses.sequence_loss(refined,disparity,valid)
        if dataset=='qpd':
            images = [(image+1)/2 for image in images]
        image_loss,image_metrics = losses.deblur_sequence_loss(images,sharp,loss_type='l1',loss_gamma=0.9)
        loss = loss+refined_loss+image_loss
        metrics.update(image_metrics)
    return loss,metrics

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset',required=True,choices=['qpd','dp5k'])
    parser.add_argument('--data-root',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--stage',type=int,choices=[1,2],default=2)
    init = parser.add_mutually_exclusive_group()
    init.add_argument('--init-backbone',help='Stage-1 state dictionary')
    init.add_argument('--init-weights',help='Initialize full model weights with a fresh optimizer')
    init.add_argument('--resume',help='Resume a training checkpoint')
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--crop-size',type=int,default=448)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--steps',type=int)
    parser.add_argument('--stop-after',type=int,help='Stop after this many new updates; retain the full learning-rate schedule')
    parser.add_argument('--save-every',type=int)
    args = parser.parse_args()
    if args.stage == 2 and not any([args.init_backbone,args.init_weights,args.resume]):
        parser.error('Stage 2 requires --init-backbone, --init-weights, or --resume')
    if args.crop_size < 64 or args.crop_size%32:
        parser.error('--crop-size must be >=64 and divisible by 32')
    args.steps = args.steps or (200000 if args.stage==1 else 400000)
    output = Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    if (output/'config.json').exists():
        raise FileExistsError('Choose a fresh output directory, including when resuming')
    random.seed(1234); np.random.seed(1234); torch.manual_seed(1234)
    model = CrossDD(args.dataset,args.stage)
    if args.init_backbone:
        backbone = CrossDD(args.dataset,1)
        load_weights(backbone,args.init_backbone)
        result = model.load_state_dict(backbone.state_dict(),strict=False)
        assert not result.unexpected_keys and all(k.startswith('crr_modules.') for k in result.missing_keys)
    elif args.init_weights:
        load_weights(model,args.init_weights)
    model.cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(),lr=0.0002,weight_decay=1e-5,eps=1e-8)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer,0.0002,args.steps+100,
        pct_start=0.01,cycle_momentum=False,anneal_strategy='linear')
    steps = 0
    if args.resume:
        checkpoint = torch.load(args.resume,map_location='cpu',weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'],strict=True)
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        steps = checkpoint['total_steps']
        if checkpoint['config']['steps'] != args.steps or checkpoint['config']['dataset'] != args.dataset or checkpoint['config']['stage'] != args.stage:
            raise ValueError('Resume dataset, stage and scheduled step count must match')
    if args.dataset=='qpd':
        dataset = QPD(datatype='dual',root=args.data_root,aug_params=dict(crop_size=(args.crop_size,args.crop_size),min_scale=0,max_scale=0,do_flip=False,yjitter=True))
    else:
        dataset = DP5KDataset(args.data_root,crop_size=args.crop_size,split='train',depth_type='dep_complet2.png',fn=4.0)
    loader = torch.utils.data.DataLoader(dataset,batch_size=args.batch_size,shuffle=True,num_workers=args.workers,drop_last=True,pin_memory=True)
    if not len(loader):
        raise ValueError('No complete training batches')
    save_every = args.save_every or len(loader)*(5 if args.dataset=='qpd' else 10)
    stop = min(args.steps,steps+args.stop_after) if args.stop_after else args.steps
    (output/'config.json').write_text(json.dumps(vars(args),indent=2))
    def save():
        torch.save({'model_state_dict':model.state_dict(),'optimizer_state_dict':optimizer.state_dict(),
            'scheduler_state_dict':scheduler.state_dict(),'total_steps':steps,'config':vars(args)},output/f'step_{steps:06d}.pth')
    while steps < stop:
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            center,lr,disp,valid,sharp = prepare_batch(batch,args.dataset)
            loss,metrics = joint_loss(model(center,lr),disp,valid,sharp,args.dataset,args.stage)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError('Non-finite gradients')
            optimizer.step(); scheduler.step(); steps += 1
            record = dict(step=steps,loss=float(loss.detach()),lr=scheduler.get_last_lr()[0],**metrics)
            with (output/'training.jsonl').open('a') as f:
                f.write(json.dumps(record)+'\n')
            if steps%100==0 or steps==1 or steps==stop:
                print(json.dumps(record),flush=True)
            if steps%save_every==0 or steps==stop:
                save()
            if steps>=stop:
                break

if __name__=='__main__':
    main()
