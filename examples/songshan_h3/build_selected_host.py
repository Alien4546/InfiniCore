#!/usr/bin/env python3
"""Optional host-only relink of the selected embedded device code and Core registry."""
import argparse,json,shutil,subprocess
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--core-install',type=Path,required=True)
 p.add_argument('--dtk-root',type=Path,default=Path('/opt/dtk'))
 p.add_argument('--output',type=Path,required=True)
 a=p.parse_args();core=a.core_install.resolve(strict=True);dtk=a.dtk_root.resolve(strict=True)
 if not(core/'include/infinicore/context/context.hpp').is_file():raise RuntimeError('Matching Core development headers required')
 if not(dtk/'include/hip/hip_runtime.h').is_file():raise RuntimeError('Matching DTK HIP headers required')
 cc=shutil.which('g++')
 if not cc:raise RuntimeError('g++ required')
 source=Path(__file__).resolve().parent;selected=source/'selected_d128'
 output=a.output.resolve();output.mkdir(parents=True,exist_ok=False)
 name='h3_nt_mha_bf16_d128_bm128_bn16_round8'
 common=[cc,'-std=c++17','-O2','-shared','-fPIC','-pthread','-D__HIP_PLATFORM_AMD__','-D_GLIBCXX_USE_CXX11_ABI=1',f'-I{dtk/"include"}',f'-I{selected}']
 commands=[common+[str(selected/(name+'.cpp')),str(selected/(name+'.generic_i64.cpp')),f'-L{dtk/"lib"}','-Wl,-rpath,$ORIGIN','-lamdhip64','-o',str(output/(name+'.so'))],common+[str(selected/'bm128_host_symbol_adapter.cpp'),f'-L{output}','-Wl,--no-as-needed','-l:'+name+'.so','-Wl,-rpath,$ORIGIN','-o',str(output/'libh3_bm128_model_adapter.so')],common+[f'-I{core/"include"}',str(source/'nt_mha_backend.cpp'),f'-L{core/"lib"}',f'-Wl,-rpath,{core/"lib"}','-linfinicore_cpp_api','-linfinirt',f'-L{dtk/"lib"}','-lamdhip64','-ldl','-Wl,-z,defs','-o',str(output/'libsongshan_nt_mha.so')]]
 for command in commands:
  print('HOST_LINK',json.dumps(command),flush=True);subprocess.run(command,check=True)
 print('SELECTED_HOST_LINK_COMPLETE; no existing runtime files replaced')
if __name__=='__main__':main()
