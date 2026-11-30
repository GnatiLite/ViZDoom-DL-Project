"""Check frozen source and portable prerequisites; record the local runtime."""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from importlib.metadata import version
import torch
import vizdoom


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    p=json.loads(Path('configs/final_protocol.json').read_text());errors=[]
    if p['status']!='frozen': errors.append('Protocol is not frozen')
    for name,expected in p['frozen_source_sha256'].items():
        path=Path(name)
        actual=hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest() if path.exists() else None
        if actual!=expected: errors.append('Source differs: '+name)
    if sys.version_info[:2]!=(3,12): errors.append('Use Python 3.12')
    for name in ('numpy','vizdoom','gymnasium','Pillow'):
        if version(name)!=p['runtime']['packages'][name]: errors.append('Package version differs: '+name)
    if not hasattr(torch.serialization,'safe_globals') or tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2])<(2,6):
        errors.append('Install supported PyTorch >=2.6')
    if args.device=='cuda' and not torch.cuda.is_available(): errors.append('CUDA unavailable')
    for ext,expected in p['scenario_sha256'].items():
        data=(Path(vizdoom.scenarios_path)/('predict_position'+ext)).read_bytes()
        if ext=='.cfg': data=data.replace(b'\r\n',b'\n');expected=p['scenario_cfg_lf_sha256']
        if hashlib.sha256(data).hexdigest()!=expected: errors.append('Scenario differs: '+ext)
    if errors:
        print('\n'.join(errors),file=sys.stderr);return 1
    record=dict(platform=platform.platform(),python=sys.version,device=args.device,
        torch_build=torch.__version__,cuda_build=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        packages={n:version(n) for n in p['runtime']['packages']})
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x') as f:json.dump(record,f,indent=2)
    print('PASS: source and prerequisites. Cross-platform behavioral validation is still required.')
    print(json.dumps(record,indent=2));return 0


if __name__=='__main__':raise SystemExit(main())
