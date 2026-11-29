"""Evaluate the released CrossDD weights using the original metric definitions."""
import argparse
import json
from pathlib import Path
import torch
from crossdd.model import CrossDD
from crossdd.checkpoints import load_weights
from crossdd.data.qpd import QPD
from crossdd.data.dp5k import DP5KDataset
from crossdd.evaluate_qpd import validate_QPD
from crossdd.evaluate_dp5k import validate_DP5K

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset',required=True,choices=['qpd','dp5k'])
    parser.add_argument('--data-root',required=True)
    parser.add_argument('--weights',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--save-images',action='store_true')
    parser.add_argument('--workers',type=int,default=2)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    if (output/'summary.json').exists():
        raise FileExistsError('Choose a fresh output directory')
    model = CrossDD(args.dataset)
    load_weights(model,args.weights)
    model.cuda().eval()
    if args.dataset == 'qpd':
        dataset = QPD(datatype='dual',aug_params={},image_set='test',root=args.data_root,
            preprocess_params=dict(crop_h=672,crop_w=896,resize_h=672,resize_w=896))
        evaluate = validate_QPD
    else:
        dataset = DP5KDataset(args.data_root,split='test',depth_type='dep_complet2.png',fn=4.0)
        evaluate = validate_DP5K
    if not len(dataset):
        raise ValueError('Empty test dataset')
    loader = torch.utils.data.DataLoader(dataset,batch_size=1,shuffle=False,num_workers=args.workers)
    result = evaluate(model,loader,iters=8,save_result=args.save_images,save_path=str(output))
    report = {'dataset':args.dataset,'sample_count':len(dataset),'metrics':result,
        'torch_version':torch.__version__,'parameter_count':sum(p.numel() for p in model.parameters())}
    (output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2))

if __name__ == '__main__':
    main()
