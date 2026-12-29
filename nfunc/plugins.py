"""Trust is granted by the application, never by a downloaded plan."""
from importlib import import_module
from importlib.metadata import entry_points
from .spec import identifier,PORT


def available():
    return sorted(entry.name for entry in entry_points(group='nfunc.plugins'))


def load(registry,plugin):
    """Load one explicitly trusted installed plugin name or module:callable."""
    if ':' in plugin:
        module,attr=plugin.split(':',1)
        for word in [*module.split('.'),attr]:
            identifier(word,PORT)
        install=getattr(import_module(module),attr)
    else:
        matches=list(entry_points(group='nfunc.plugins',name=plugin))
        if len(matches)!=1:
            raise LookupError(f'Expected one installed plugin {plugin!r}, found {len(matches)}')
        install=matches[0].load()
    return registry.install(install)
