"""Export a trained nnU-Net 2d network to ONNX (latency only) + deploy.json carrying its test Dice.
    nnunet env:  python scripts/nnunet_onnx.py kvasir 501 [epochs]   (called at the end of scripts/nnunet.sh)
"""
import json, os, sys, torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
ds, did = sys.argv[1], sys.argv[2]
ep = sys.argv[3] if len(sys.argv) > 3 else "250"
tr = 'nnUNetTrainer_1epoch' if ep == '1' else f'nnUNetTrainer_{ep}epochs'
d = f'nnunet_data/results/Dataset{did}_{ds}/{tr}__nnUNetPlans__2d'
p = nnUNetPredictor(device=torch.device('cpu'))
p.initialize_from_trained_model_folder(d, use_folds=(0,), checkpoint_name='checkpoint_best.pth')
net = p.network.eval()
net.load_state_dict(p.list_of_parameters[0])
if hasattr(net, 'decoder'): net.decoder.deep_supervision = False
out = f'deploy/{ds}/nnunet_2d'; os.makedirs(out, exist_ok=True)
x = torch.randn(1, 3, 256, 256)
torch.onnx.export(net, x, f'{out}/model_fp32.onnx', opset_version=17, dynamo=False, input_names=['input'], output_names=['logits'])
from torch.utils.flop_counter import FlopCounterMode
with FlopCounterMode(display=False) as fc: net(x)
r = json.load(open(f'nnunet_data/results_{ds}.json'))
json.dump({'dataset': ds, 'model': 'nnunet_2d', 'params_M': sum(q.numel() for q in net.parameters())/1e6,
           'gmacs': fc.get_total_flops()/2e9,
           'note': 'single forward, no TTA; Dice is from nnUNetv2_predict (mirror TTA, z-score norm outside graph)',
           'eval': {'model_fp32.onnx': {'dice': r['test']['dice']}}}, open(f'{out}/deploy.json', 'w'), indent=1)
print(ds, open(f'{out}/deploy.json').read())
