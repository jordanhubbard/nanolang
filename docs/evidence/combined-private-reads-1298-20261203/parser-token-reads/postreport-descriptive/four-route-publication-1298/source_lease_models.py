"""I authorize finite source patch sites using original code and strong live values."""
import types
from unittest import mock
VIRTUAL='/__nanolang_clock_source_models_1349__'
FILES=frozenset(('check_native_live_control.py','check_native_alarm_control.py','check_native_identity_controls.py'))

def constants(code):
    result=[code]
    for value in code.co_consts:
        if type(value) is types.CodeType:result.extend(constants(value))
    return result

class SourceLeases:
    """I author this enforcer separately; effect-fence wiring is still required."""
    def __init__(self,owners,site_table,binding_module):
        self.owners=owners;self.rows=site_table['rows'];self.binding=binding_module;self.contexts={};self.stack=[];self.receipts=[]
    def require(self,ok,message):
        if not ok:
            error=self.binding.BindingRefusal(message);case=self.owners.current
            self.owners.latch.capture(error,'source-lease',None if case is None else case['ordinal']);raise error
    def register(self,module,file):
        self.require(file in FILES and type(module) is types.ModuleType,'I require my finite source lease module.')
        fn=module.run_case
        self.require(type(fn) is types.FunctionType and fn.__globals__ is module.__dict__ and fn.__code__.co_filename==VIRTUAL+'/'+file,'I require my actual selected run_case code.')
        context=dict(module=module,file=file,root=fn.__code__,codes=constants(fn.__code__))
        for code in context['codes']:
            self.require(id(code) not in self.contexts,'I register each actual code object once.');self.contexts[id(code)]=(code,context)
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
        bound={}
        if attribute in ('tick','select') or any(name in local for name in ('original_tick','selector')):
            for name,obj,attr,kind in (('original_tick',m.pump,'tick','pump'),('selector',m.pump.selector,'select','selector')):
                # Later with-items can observe an already installed instance
                # replacement. Its original inherited proof remains in the
                # active LIFO lease; never classify that temporary shadow as a
                # new allowed inherited method.
                leases=[lease for lease in self.stack if lease['target'] is obj and lease['attribute']==attr]
                bound[name]=(leases[-1]['before'],leases[-1]['installed']) if leases else (self.binding.Binding(obj,attr,context['file'],kind),self.binding.ABSENT)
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
        original=value
        if attribute=='make_queue' and context['file']=='check_native_identity_controls.py':
            self.require(target is n.capture.notice_module and local.get('queue_order') is case['identity_queue_order'],'I require my actual identity notice queue order.')
            value=self.owners.identity_queue_factory(value,module,target,row);patcher.new=value
        receipt=dict(file=context['file'],case=case['ordinal'],attribute=attribute,target=row['target'],call_span=row['call_span'],ast_sha256=row['ast_sha256'],entered=False,restored=False,original_replacement_verified=True,queue_adapter=value is not original)
        lease=dict(patcher=patcher,target=target,attribute=attribute,before=before,original=original,installed=value,row=row,receipt=receipt,case=case)
        self.receipts.append(receipt);return lease
    def entered(self,lease):
        target=lease['target'];name=lease['attribute'];installed=getattr(target,name)
        if lease['installed'] is mock.DEFAULT:lease['installed']=installed
        self.require(installed is lease['installed'],'I require my exact installed source replacement.')
        try:lease['before'].installed(installed)
        except BaseException as error:self.owners.latch.capture(error,'source-binding-installed',lease['case']['ordinal']);raise
        self.stack.append(lease);lease['receipt']['entered']=True
    def exited(self,lease):
        self.require(self.stack and self.stack[-1] is lease,'I require global LIFO source lease restoration.')
        # Effects invokes the actual mock exit first; this helper observes its
        # restoration and never repairs a source target or owner state itself.
        try:self.binding.verify_binding(lease['before'])
        except BaseException as error:self.owners.latch.capture(error,'source-binding-restoration',lease['case']['ordinal']);raise
        self.stack.pop();lease['receipt'].update(restored=True,binding=lease['before'].receipt())
    def end_case(self,case):
        self.require(not self.stack,'I require all source leases restored before owner acknowledgment.')
        rows=[r for r in self.receipts if r['case']==case['ordinal']]
        self.require(all(r['entered'] and r['restored'] for r in rows),'I require every admitted source lease completed.')
        # Exact per-row activation counts, direct w.p/i.cap receipts and the
        # complete scope/closure negative controls are still required wiring.
