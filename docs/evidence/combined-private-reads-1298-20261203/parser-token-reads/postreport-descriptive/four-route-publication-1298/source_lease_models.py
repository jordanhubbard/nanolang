"""I authorize finite source patch sites using original code and strong live values."""
import selectors,types
from unittest import mock
VIRTUAL='/__nanolang_clock_source_models_1349__'
FILES=frozenset(('check_native_live_control.py','check_native_alarm_control.py','check_native_identity_controls.py'))

def constants(code):
    result=[code]
    for value in code.co_consts:
        if type(value) is types.CodeType:result.extend(constants(value))
    return result

class SourceLeases:
    """I enforce original source leases inside my finite effect fence."""
    def __init__(self,owners,site_table,binding_module):
        self.owners=owners;self.binding=binding_module
        self.selector_class=selectors.DefaultSelector;self.selector_walk=binding_module.class_walk(self.selector_class,'select');self.selector_function=self.selector_walk[-1][1];self.require(type(self.selector_function) is types.FunctionType,'I require my exact per-interpreter Python selector function.');self.selector_code=self.selector_function.__code__;self.selector_globals=selectors.__dict__
        self.owners=owners;self.rows=site_table['rows'];self.binding=binding_module;self.contexts={};self.stack=[];self.receipts=[];self.sequence=0
    def require(self,ok,message):
        if not ok:
            error=self.binding.BindingRefusal(message);case=self.owners.current
            self.owners.latch.capture(error,'source-lease',None if case is None else case['ordinal']);raise error
    def register(self,module,file):
        self.require(file in FILES and type(module) is types.ModuleType,'I require my finite source lease module.')
        fn=module.run_case
        self.require(type(fn) is types.FunctionType and fn.__globals__ is module.__dict__ and fn.__code__.co_filename==VIRTUAL+'/'+file,'I require my actual selected run_case code.')
        pin=self.owners.loader.code_pins.get(id(fn));self.require(pin is not None and pin['function'] is fn and pin['code'] is fn.__code__ and pin['globals'] is module.__dict__ and pin['file']==file,'I require my captured Buffer code pin before source wrapping.')
        context=dict(module=module,file=file,root=fn.__code__,codes=constants(fn.__code__))
        for code in context['codes']:
            self.require(id(code) not in self.contexts,'I register each actual code object once.');self.contexts[id(code)]=(code,context)
    def method_pin(self,binding,role,case):
        self.require(binding.kind=='inherited','I require the allowlisted inherited method kind.')
        fn=binding.function
        if role=='selector':
            self.require(binding.target_type is self.selector_class and self.binding.same_walk(binding.walk,self.selector_walk) and fn is self.selector_function and fn.__code__ is self.selector_code and fn.__globals__ is self.selector_globals and fn.__code__.co_filename==selectors.__file__,'I require my exact per-interpreter selector code and globals.')
        else:
            pin=self.owners.loader.code_pins.get(id(fn));owner=case['owner'];base=case['class'].__bases__[0];base_tick=base.__dict__['tick'];base_pin=self.owners.loader.code_pins.get(id(base_tick))
            self.require(binding.target_type is case['class'] and pin is not None and pin['function'] is fn and pin['code'] is fn.__code__ and pin['globals'] is fn.__globals__ is owner.__dict__ and pin['file']=='controller_owner.py','I require my selected OwnedPump tick code and globals.')
            self.require(base is owner.io.capture.Pump and base_pin is not None and base_pin['function'] is base_tick and base_pin['code'] is base_tick.__code__ and base_pin['globals'] is base_tick.__globals__ is owner.io.capture.__dict__ and base_pin['file']=='process_pump.py','I require my selected superclass tick code and globals.')
        return True
    def resolve(self,expression,local,global_):
        parts=expression.split('.');self.require(all(p.isidentifier() for p in parts),'I refuse an executable lease target expression.')
        self.require(parts[0] in local or parts[0] in global_,'I require my original target root.')
        value=local[parts[0]] if parts[0] in local else global_[parts[0]]
        for name in parts[1:]:value=getattr(value,name)
        return value
    def closure(self,fn,context,local,bound=None,class_=None):
        self.require(type(fn) is types.FunctionType and fn.__globals__ is context['module'].__dict__ and any(fn.__code__ is code for code in context['codes']),'I require my original replacement code constant and globals.')
        names=fn.__code__.co_freevars;cells=fn.__closure__ or ()
        self.require(len(names)==len(cells),'I require my complete actual replacement closure.')
        for name,cell in zip(names,cells):
            value=cell.cell_contents
            if name=='__class__':self.require(class_ is not None and value is class_,'I require the actual Process class cell.')
            elif name in ('original_tick','selector'):
                self.require(bound is not None and name in bound,'I require my observed method-cell binding.')
                try:
                    binding,installed=bound[name];binding.closure(value,active_replacement=installed)
                except BaseException as error:self.owners.latch.capture(error,'source-method-closure',self.owners.current['ordinal']);raise
            else:self.require(name in local and value is local[name],'I require each original closure cell strong identity: '+name)
    def prepare(self,patcher,target,attribute,site):
        # Effects must capture these fields directly in its object_patch caller,
        # before mock enters. I never search arbitrary frames or authorize a
        # replacement by its name, line or equality alone.
        code,line,local,global_=site;entry=self.contexts.get(id(code))
        self.require(entry is not None and entry[0] is code,'I refuse an unregistered source patch code.')
        context=entry[1];module=context['module'];case=self.owners.current
        self.require(case is not None and case['module'] is module and global_ is module.__dict__ and local.get('m') is case['state'],'I require my actual current source model and checker globals.')
        matches=[row for row in self.rows if row['file']==context['file'] and row['attribute']==attribute and row['call_line']==line and row['call_scope'][-1]['line']==code.co_firstlineno]
        self.require(len(matches)==1,'I require one exact source AST patch site.');row=matches[0]
        self.require(self.resolve(row['target'],local,global_) is target,'I require the exact observed patch target.')
        n=module.n;m=case['state'];role='pump' if target is m.pump and attribute=='tick' else 'selector' if target is m.pump.selector and attribute=='select' else 'stored'
        try:before=self.binding.Binding(target,attribute,context['file'],role)
        except BaseException as error:self.owners.latch.capture(error,'source-binding-entry',case['ordinal']);raise
        if role in ('pump','selector'):self.method_pin(before,role,case)
        bound={}
        if attribute in ('tick','select') or any(name in local for name in ('original_tick','selector')):
            for name,obj,attr,kind in (('original_tick',m.pump,'tick','pump'),('selector',m.pump.selector,'select','selector')):
                # Later with-items can observe an already installed instance
                # replacement. Its original inherited proof remains in the
                # active LIFO lease; never classify that temporary shadow as a
                # new allowed inherited method.
                leases=[lease for lease in self.stack if lease['target'] is obj and lease['attribute']==attr]
                binding=leases[-1]['before'] if leases else self.binding.Binding(obj,attr,context['file'],kind);self.method_pin(binding,kind,case)
                bound[name]=(binding,leases[-1]['installed'] if leases else self.binding.ABSENT)
        value=patcher.new
        if row['replacement'] is None:
            self.require(context['file']=='check_native_live_control.py' and target is n.files.ReportFile and attribute=='evidence' and value is mock.DEFAULT,'I require my one original report-evidence side-effect site.')
            error=patcher.kwargs.get('side_effect');self.require(set(patcher.kwargs)=={'side_effect'} and type(error) is RuntimeError and error.args==('modeled report evidence failure',),'I require my exact original evidence failure.')
        elif row['replacement_kind']=='ClassDef':
            self.require(type(value) is type and value.__bases__==(module.w.legacy.SimulatedPopen,),'I require my original modeled Process base.')
            methods={name:fn for name,fn in value.__dict__.items() if type(fn) is types.FunctionType}
            self.require(set(methods)=={'__init__','emit','command','finish'},'I require every original Process method.')
            for fn in methods.values():self.closure(fn,context,local,bound,value)
        elif row['replacement_kind'] in ('FunctionDef','Lambda'):
            self.closure(value,context,local,bound)
            self.require(value.__code__.co_firstlineno==row['replacement_line'],'I require my exact replacement definition.')
        elif row['replacement']=='os.fsencode(executable)':
            self.require(attribute=='EXE' and target is module.g and type(value) is bytes and value==module.os.fsencode(local['executable']),'I require my actual original executable bytes.')
        else:self.require(False,'I refuse an unlisted replacement form.')
        if attribute=='make_exit_notice' and context['file']=='check_native_identity_controls.py':
            cells=dict(zip(value.__code__.co_freevars,value.__closure__ or ()))
            self.require(set(cells)=={'make_notice','queue_order','queues'},'I require my original identity notice closure names.')
            order=cells['queue_order'].cell_contents;queues=cells['queues'].cell_contents
            self.require(type(order) is list and not order and type(queues) is dict and not queues and case.get('identity_queue_order') is None,'I require fresh actual identity queue containers.')
            case['identity_queue_order']=order;case['identity_queues']=queues
        if attribute=='prepared_unchanged':self.owners.publications.observe_prepared_patch(case,module,value)
        if attribute=='_identity_retained_queries':
            ctx=self.owners.publications.contexts[id(n)];prior=before.prior
            if case['spec']['kind']=='post-public-retained-refusal':
                self.require(self.owners.publications.is_guard(target,attribute,prior),'I require my exact active strict identity-query guard.')
                self.require(self.owners.publications.guarded_original(target,attribute,prior) is ctx['retained_queries'],'I require my selected identity-query function beneath the strict guard.')
            else:self.require(prior is ctx['retained_queries'],'I require the actual original identity-query binding.')
        if attribute=='readback':self.require(before.prior is self.owners.publications.contexts[id(n)]['public_recorder'],'I require the exact actual public recorder beneath the source wrapper.')
        original=value
        if attribute=='make_queue' and context['file']=='check_native_identity_controls.py':
            self.require(target is n.capture.notice_module and local.get('queue_order') is case['identity_queue_order'],'I require my actual identity notice queue order.')
            value=self.owners.identity_queue_factory(value,module,target,row);patcher.new=value
        receipt=dict(file=context['file'],case=case['ordinal'],attribute=attribute,target=row['target'],call_span=row['call_span'],ast_sha256=row['ast_sha256'],entered=False,restored=False,entered_sequence=None,restored_sequence=None,original_replacement_verified=True,queue_adapter=value is not original)
        lease=dict(patcher=patcher,target=target,attribute=attribute,before=before,original=original,installed=value,row=row,receipt=receipt,case=case)
        self.receipts.append(receipt);return lease
    def entered(self,lease):
        target=lease['target'];name=lease['attribute'];installed=getattr(target,name)
        if lease['installed'] is mock.DEFAULT:lease['installed']=installed
        self.require(installed is lease['installed'],'I require my exact installed source replacement.')
        try:lease['before'].installed(installed)
        except BaseException as error:self.owners.latch.capture(error,'source-binding-installed',lease['case']['ordinal']);raise
        self.sequence+=1;self.stack.append(lease);lease['receipt'].update(entered=True,entered_sequence=self.sequence)
    def exited(self,lease):
        self.require(self.stack and self.stack[-1] is lease,'I require global LIFO source lease restoration.')
        # Effects invokes the actual mock exit first; this helper observes its
        # restoration and never repairs a source target or owner state itself.
        try:self.binding.verify_binding(lease['before'])
        except BaseException as error:self.owners.latch.capture(error,'source-binding-restoration',lease['case']['ordinal']);raise
        self.stack.pop();self.sequence+=1;lease['receipt'].update(restored=True,restored_sequence=self.sequence,binding=lease['before'].receipt())
    def end_case(self,case):
        self.require(not self.stack,'I require all source leases restored before owner acknowledgment.')
        rows=[r for r in self.receipts if r['case']==case['ordinal']]
        self.require(all(r['entered'] and r['restored'] for r in rows),'I require every admitted source lease completed.')
        expected=case['spec']['expected_source_lease_activations']
        self.require(len({r['ast_sha256'] for r in expected})==len(expected),'I require unique expected source sites.')
        actual={r['ast_sha256']:0 for r in expected}
        for row in rows:
            self.require(row['ast_sha256'] in actual,'I refuse an extra source lease receipt.');actual[row['ast_sha256']]+=1
        self.require(all(actual[r['ast_sha256']]==r['count'] for r in expected),'I require exact per-site source activation counts.')
        case['source_lease_counts']=[dict(ast_sha256=r['ast_sha256'],expected=r['count'],actual=actual[r['ast_sha256']]) for r in expected]
