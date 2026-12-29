"""NFunc public SDK."""
from .spec import ABI, FunctionSpec, TensorSpec, SpecError
from .registry import Registry, ResolveError, Binding
from .compiler import Program, Plan, compile_program, CompileError, ExecutionError
from .memory import Memory
from .remote import connect, expose, discover

__version__='0.1.1'
__all__=['ABI','TensorSpec','FunctionSpec','SpecError','Registry','ResolveError',
         'Binding','Program','Plan','compile_program','CompileError','ExecutionError',
         'Memory','connect','expose','discover']
