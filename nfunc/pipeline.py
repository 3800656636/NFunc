"""Expose the same compiled graph as a service, a streaming transform or a cancellable batch."""
from .registry import Registry
from .remote import expose
from .spec import SpecError


def serve_plan(node,plan,name,*,provider='plan',version='1.0.0'):
    registry=Registry()
    spec=plan.as_spec(name,provider,version)
    registry.register(spec,plan.run)
    expose(node,registry)
    return spec


def batch_action(node,plan,name,*,limit=128):
    """Sequential per-request evaluation. Cancellation is cooperative between items."""
    if type(limit) is not int or limit<=0:
        raise ValueError('Expected a positive batch limit')
    def run(ctx,*,items):
        if not isinstance(items,list) or len(items)>limit:
            raise SpecError('Invalid action batch')
        results=[]
        for i,item in enumerate(items):
            ctx.check_cancelled()
            results.append(plan.run(**item))
            ctx.feedback({'completed':i+1,'total':len(items)})
        return {'items':results}
    node.action(name,run,spec={'format':'nfunc.batch/1','limit':limit,
                               'item':plan.as_spec('item').to_dict()})


def stream(node,plan,source,target,*,count=None,maxsize=16,timeout=None,ready=None):
    """Subscribe, evaluate and publish. Stop on invalid inputs rather than emit stale results."""
    if source==target:
        raise ValueError('A stream cannot publish directly to its own source')
    if count is not None and (type(count) is not int or count<=0):
        raise ValueError('Expected a positive message count')
    seen=0
    with node.subscribe(source,maxsize=maxsize) as sub:
        if ready is not None:
            ready()
        while count is None or seen<count:
            values=sub.get(timeout=timeout)
            if not isinstance(values,dict):
                raise SpecError('Stream messages must be dictionaries of inputs')
            node.publish(target,plan.run(**values))
            seen+=1
        return {'processed':seen,'dropped':sub.dropped}
