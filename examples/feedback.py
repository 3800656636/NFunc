"""A small stateful composition. The model stays frozen. Memory belongs to the application."""
import numpy as np
from nfunc import Memory, Registry, TensorSpec, Program
from nfunc.models import register


def main():
    r=Registry()
    r.install(register)
    predict=r.resolve('hinge.will_tip','B')
    counter=TensorSpec('int32',('B',),semantic='consecutive.tipping')
    @r.function('count', inputs={'hit':predict.outputs['tip'],'previous':counter},outputs={'count':counter})
    def count(hit,previous):
        return {'count':np.where(hit,previous+1,0).astype(np.int32)}
    plan=(Program(dict(predict.inputs,previous=counter))
          .call('tip','hinge.will_tip',{'body':'$body','force':'$force'},provider='B')
          .call('update','count',{'hit':'tip.tip','previous':'$previous'})
          .output(count='update.count',hit='tip.tip').compile(r))
    memory=Memory({'n':counter},{'n':[0]})
    memory.mount(r,'watch',plan,read={'previous':'n'},write={'n':'count'})
    for force in (3.,7.,8.,3.):
        out=r.call('watch',{'body':[[1.,.30,.15,.80,1.,.15]],'force':[force]})
        print(force,'N',out,'revision',memory.revision)
    memory.reset()


if __name__=='__main__':
    main()
