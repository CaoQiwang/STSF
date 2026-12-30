"""Check the fixed official release from a local archive. No network requests."""
from server_guard import server_only
if __name__ == "__main__":
    server_only()
import argparse,io,json,zipfile
from pathlib import Path
import numpy as np
from run import VERSION,ROOT,HOME,load_data

def main(zip_path,data,save=None):
    root=f'VisiFold-{VERSION}/'
    with zipfile.ZipFile(zip_path) as z:
        paths=[p for p in (HOME/'vendor').rglob('*') if p.is_file() and '__pycache__' not in str(p) and p.name!='.DS_Store']
        for path in paths:
            relative=path.relative_to(HOME/'vendor').as_posix()
            assert z.read(root+relative)==path.read_bytes(), relative
        result=dict(version=VERSION,verified_files=sorted(p.relative_to(HOME/'vendor').as_posix() for p in paths))
        for ds in ('PEMS04','PEMS08'):
            with np.load(io.BytesIO(z.read(root+'data/'+ds+'/data.npz')),allow_pickle=False) as f:
                original=f['data']
            new,cuts,flag,group,count=load_data(ds,data)
            np.testing.assert_array_equal(original.astype('float32'),new)
            with np.load(data/ds/(ds+'.npz'),allow_pickle=False) as f:
                np.testing.assert_array_equal(f['data'][:,:,0],original[:,:,0])
            result[ds]=dict(shape=list(new.shape),flow_equal=True,all_features_float32_equal=True,
                            cuts=list(cuts),strict=int(flag.sum()),distinct=len(count))
    print(json.dumps(result,indent=2))
    if save: save.write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('zip',type=Path)
    p.add_argument('--data',type=Path,default=ROOT)
    p.add_argument('--save',type=Path)
    args=p.parse_args()
    main(args.zip,args.data,args.save)
