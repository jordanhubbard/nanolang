"""I retain actual slots and Python method receivers; I execute only after COMPLETE."""
import types
from unittest import mock

ABSENT=object()
CHECKERS=frozenset(('check_native_live_control.py','check_native_identity_controls.py','check_native_alarm_control.py'))
INHERITED=frozenset((checker,role,name) for checker in CHECKERS for role,name in (('pump','tick'),('selector','select')))
class BindingRefusal(RuntimeError):pass

def need(ok,label):
    if not ok:raise BindingRefusal('I refuse my binding '+label+'.')

def class_walk(cls,name):
    """I inspect raw class mappings without resolving their descriptors."""
    rows=[]
    for base in type.__getattribute__(cls,'__mro__'):
        namespace=type.__getattribute__(base,'__dict__');value=namespace.get(name,ABSENT)
        rows.append((base,value))
        if value is not ABSENT:break
    return tuple(rows)

def same_walk(left,right):
    return len(left)==len(right) and all(a is b and x is y for (a,x),(b,y) in zip(left,right))

def ordinary_access(cls):
    getter=class_walk(cls,'__getattribute__');fallback=class_walk(cls,'__getattr__')
    return getter[-1][1] is object.__getattribute__ and all(v is ABSENT for _,v in fallback)

def namespace(target):
    if type(target) is types.ModuleType:return types.ModuleType.__getattribute__(target,'__dict__')
    if isinstance(target,type):
        need(type(target) is type,'plain metaclass');return type.__getattribute__(target,'__dict__')
    need(ordinary_access(type(target)),'default attribute access')
    descriptor=class_walk(type(target),'__dict__')[-1][1]
    need(descriptor is not ABSENT,'missing namespace')
    need(type(descriptor) is types.GetSetDescriptorType and descriptor.__name__=='__dict__' and any(descriptor.__objclass__ is cls for cls in type.__getattribute__(type(target),'__mro__')),'namespace descriptor')
    value=object.__getattribute__(target,'__dict__')
    need(type(value) is dict,'ordinary namespace')
    return value

class Binding:
    def __init__(self,target,name,checker,role,*,synthetic=False):
        need(type(name) is str,'attribute spelling')
        self.target=target;self.name=name;self.target_type=type(target);self.checker=checker;self.role=role;self.synthetic=synthetic
        ns=namespace(target);self.slot=ns.get(name,ABSENT);self.walk=()
        if self.slot is not ABSENT:
            self.kind='stored';self.prior=getattr(target,name)
            need(self.prior is self.slot,'stored resolved identity')
            self.receiver=None;self.function=None
        else:
            need((checker,role,name) in INHERITED or synthetic,'inherited allowlist')
            need(not isinstance(target,(type,types.ModuleType)),'instance receiver')
            self.walk=class_walk(self.target_type,name)
            need(self.walk and type(self.walk[-1][1]) is types.FunctionType,'Python defining descriptor')
            self.prior=getattr(target,name)
            need(type(self.prior) is types.MethodType,'exact method type')
            need(self.prior.__self__ is target and self.prior.__func__ is self.walk[-1][1],'entry receiver and function')
            self.kind='inherited';self.receiver=target;self.function=self.prior.__func__
        self.entered=False;self.restored=False
    def closure(self,value,*,active_replacement=ABSENT):
        """I use the same static slot proof for captured original_tick/selector cells."""
        if active_replacement is ABSENT:verify_binding(self)
        else:
            need(type(self.target) is self.target_type,'closure target type')
            ns=namespace(self.target)
            need(ns.get(self.name,ABSENT) is active_replacement and getattr(self.target,self.name) is active_replacement,'closure active raw slot')
            need(self.kind=='inherited' and same_walk(class_walk(type(self.target),self.name),self.walk),'closure active MRO')
        if self.kind=='inherited':
            need(type(value) is types.MethodType,'closure method type')
            need(value.__self__ is self.receiver,'closure receiver')
            need(value.__func__ is self.function,'closure function')
        else:need(value is self.prior,'closure stored identity')
        return True
    def installed(self,value):
        need(type(self.target) is self.target_type,'installed target type')
        ns=namespace(self.target)
        need(self.name in ns and ns[self.name] is value and getattr(self.target,self.name) is value,'installed raw slot')
        self.entered=True
    def receipt(self):
        return dict(checker=self.checker,role=self.role,attribute=self.name,kind=self.kind,entry_slot_present=self.slot is not ABSENT,entered=self.entered,restored=self.restored,method_receiver_verified=self.kind=='inherited',method_function_verified=self.kind=='inherited',static_mro_verified=self.kind=='inherited',synthetic=self.synthetic)

def verify_binding(binding,*,disabled=frozenset()):
    """I share this exact function between real restore checks and inert witnesses."""
    need(type(disabled) is frozenset and disabled<=frozenset(('slot-presence','raw-slot','method-type','receiver','function','mro')),'guard selection')
    need(not disabled or binding.synthetic,'synthetic sensitivity scope')
    target=binding.target;name=binding.name
    need(type(target) is binding.target_type,'target type')
    ns=namespace(target);current=ns.get(name,ABSENT)
    if 'slot-presence' not in disabled:need((current is ABSENT)==(binding.slot is ABSENT),'slot presence')
    if binding.kind=='stored':
        if 'raw-slot' not in disabled:need(current is binding.slot,'raw slot')
        # The raw-slot check is the identity proof; getattr must agree as well.
        if 'raw-slot' not in disabled:need(getattr(target,name) is binding.prior,'resolved stored identity')
    else:
        # Presence and raw-slot checks are separate for an inherited row. A
        # leftover shadow is refused by presence even if it wraps the same pair.
        if 'mro' not in disabled:need(same_walk(class_walk(type(target),name),binding.walk),'static MRO')
        value=getattr(target,name)
        if 'method-type' not in disabled:need(type(value) is types.MethodType,'exact method type')
        if 'receiver' not in disabled:need(getattr(value,'__self__',ABSENT) is binding.receiver,'receiver')
        if 'function' not in disabled:need(getattr(value,'__func__',ABSENT) is binding.function,'function')
    binding.restored=True
    return True

def selftests():
    """I author controls here; AST inspection has not executed them."""
    rows=[]
    class Parent:
        def method(self):return 1
        def other(self):return 2
    class Child(Parent):pass
    class Stored:pass
    def stored():
        target=Stored();target.fn=lambda:1;return target
    def make():
        target=Child();return target,Binding(target,'method','synthetic','method',synthetic=True)
    def passed(name):rows.append(dict(name=name,passed=True))
    def refuses(name,fn,message):
        try:fn()
        except BindingRefusal as error:need(error.args==('I refuse my binding '+message+'.',),'exact control refusal');passed(name)
        else:raise BindingRefusal('I require my binding control refusal: '+name+'.')
    target,binding=make();prior=target.method
    with mock.patch.object(target,'method',lambda:9):binding.installed(target.method)
    need('method' not in target.__dict__ and target.method is not prior,'real mock deletes inherited shadow')
    verify_binding(binding);binding.closure(prior);passed('real mock inherited restore creates fresh wrapper')
    target=stored();binding=Binding(target,'fn','synthetic','stored',synthetic=True)
    with mock.patch.object(target,'fn',lambda:2):binding.installed(target.fn)
    verify_binding(binding);passed('real mock stored restore')
    target,binding=make();refuses('closure foreign receiver',lambda:binding.closure(Child().method),'closure receiver')
    refuses('closure wrong function',lambda:binding.closure(target.other),'closure function')
    # Each disabled witness passes only by disabling its named guard. No real
    # target or owner verifier is used by these standalone objects.
    target,binding=make();target.method=target.method
    refuses('leftover original shadow',lambda:verify_binding(binding),'slot presence')
    verify_binding(binding,disabled=frozenset(('slot-presence',)));passed('slot-presence disabled witness')
    target=stored();binding=Binding(target,'fn','synthetic','stored',synthetic=True);target.fn=lambda:2
    refuses('raw stored slot changed',lambda:verify_binding(binding),'raw slot')
    verify_binding(binding,disabled=frozenset(('raw-slot',)));passed('raw-slot disabled witness')
    # These deliberately mutate the synthetic snapshot's captured references,
    # isolating one comparison without defeating another guard first.
    target,binding=make();binding.receiver=Child()
    refuses('foreign receiver',lambda:verify_binding(binding),'receiver')
    verify_binding(binding,disabled=frozenset(('receiver',)));passed('receiver disabled witness')
    target,binding=make();binding.function=Parent.other
    refuses('wrong function',lambda:verify_binding(binding),'function')
    verify_binding(binding,disabled=frozenset(('function',)));passed('function disabled witness')
    class Wrapper:
        pass
    target,binding=make();wrapper=Wrapper();wrapper.__self__=target;wrapper.__func__=binding.function
    target.method=wrapper
    # I change only this synthetic snapshot's raw slot expectation to isolate
    # the exact-type guard from the independently tested presence guard.
    binding.slot=wrapper
    refuses('duck wrapper',lambda:verify_binding(binding),'exact method type')
    verify_binding(binding,disabled=frozenset(('method-type',)));passed('method-type disabled witness')
    target,binding=make();Child.method=Parent.method
    try:
        refuses('shadow inserted before defining class',lambda:verify_binding(binding),'static MRO')
        verify_binding(binding,disabled=frozenset(('mro',)));passed('MRO disabled witness')
    finally:del Child.method
    target,binding=make();old=Parent.method;Parent.method=Parent.other
    try:refuses('defining descriptor swapped',lambda:verify_binding(binding),'static MRO')
    finally:Parent.method=old
    for label,value in (('staticmethod',staticmethod(lambda:1)),('classmethod',classmethod(lambda cls:1)),('property',property(lambda self:1)),('builtin',list.append)):
        cls=type('RefusedDescriptor',(),{'method':value});target=cls()
        refuses(label,lambda target=target:Binding(target,'method','synthetic','method',synthetic=True),'Python defining descriptor')
    class Slots:
        __slots__=()
        def method(self):return 1
    refuses('slots target',lambda:Binding(Slots(),'method','synthetic','method',synthetic=True),'missing namespace')
    class Custom:
        def __getattribute__(self,name):return object.__getattribute__(self,name)
        def method(self):return 1
    refuses('custom attribute access',lambda:Binding(Custom(),'method','synthetic','method',synthetic=True),'default attribute access')
    invoked=[]
    class ForeignNamespace:
        @property
        def __dict__(self):invoked.append(True);return {}
        def method(self):return 1
    refuses('namespace property not invoked',lambda:Binding(ForeignNamespace(),'method','synthetic','method',synthetic=True),'namespace descriptor')
    need(not invoked,'non-invoking namespace refusal');passed('namespace getter remains untouched')
    class Meta(type):pass
    foreign=Meta('ForeignMeta',(),{'fn':lambda:1})
    refuses('custom metaclass',lambda:Binding(foreign,'fn','synthetic','stored',synthetic=True),'plain metaclass')
    target=Child()
    refuses('unlisted inherited row',lambda:Binding(target,'method','foreign','method'),'inherited allowlist')
    return rows
