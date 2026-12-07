"""I test six reported envelopes and their explicit frontier; I run no native work."""
import ast,copy,dataclasses,hashlib,json,types
from unittest.mock import patch
ROUTES=('live','wrong-parent','nonfatal','alarm','forced','held-writer')
TRUE=('reported_control_document_relations_match','reported_publication_projection_bound','reported_protocol_projection_bound','reported_run_uid_bound','reported_raw_query_lifecycle_bound')
def need(ok,label):
    if not ok:raise AssertionError(label)
def encode(value):return (json.dumps(value,indent=2,ensure_ascii=True,allow_nan=False)+'\n').encode()
def sha(raw):return hashlib.sha256(raw).hexdigest()
def exact(action,kind,args=None,reason=None):
    error=None
    try:action()
    except BaseException as caught:error=caught
    need(type(error) is kind,'I require my exact document-control error class.')
    if args is not None:need(error.args==args,'I require my exact document-control refusal text.')
    if reason is not None:need(error.reason==reason,'I require my attributed private document guard.')
    return error

def variant(raw,module,function,before,after):
    tree=ast.parse(raw);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==function);text=ast.get_source_segment(raw.decode(),node)
    need(text.count(before)==1,'I require one exact private document guard.');at=text.index(before);changed=text[:at]+after+text[at+len(before):];need(changed[:at]+before+changed[at+len(after):]==text,'I require my exact document guard inverse.')
    code=compile(changed,module.__file__,'exec',dont_inherit=True,optimize=__import__('sys').flags.optimize);codes=[c for c in code.co_consts if type(c) is types.CodeType and c.co_name==function];original=getattr(module,function)
    need(len(codes)==1 and codes[0].co_freevars==original.__code__.co_freevars,'I retain my guard closure shape.')
    fn=types.FunctionType(codes[0],module.__dict__,function,original.__defaults__,original.__closure__);fn.__kwdefaults__=original.__kwdefaults__
    return fn,dict(function=function,before=before,after=after,original_sha256=sha(text.encode()),variant_sha256=sha(changed.encode()),inverse_checked=True)

def run(run,fixtures,direct,monitor,call,good,wrapper):
    rows=[];sensitivities=[];delegations=[];raw=run.raw('reader/reader_control_document.py')
    for route in ROUTES:
        base=fixtures.build(route);values=fixtures.arguments(base);negatives=[];schema=fixtures.plan[route]
        with monitor.monitored():
            with direct.graph() as document:
                result=document.verify(*values);life=document.raw_lifecycle.verify(*values)
                need(type(result) is document.Result and result.lifecycle==life and result.reported_effective_uid==1001 and result.controller_pid==100,'I require my six-route composed typed positive.')
                flags=[f.name for f in dataclasses.fields(document.Result) if f.type is bool]
                need(set(TRUE)<=set(flags) and all(getattr(result,name) is (name in TRUE) for name in flags),'I preserve every document authority boundary.')
                need(list(result.envelope_data_keys)==schema['data_keys'] and list(result.raw_child_unvalidated_data_keys)==schema['raw_child_expected_unvalidated_data_keys'] and list(result.raw_child_record_only_fields)==schema['raw_child_expected_record_only_fields'] and list(result.obligations)==schema['document_obligations'],'I require the exact approved six-route frontier.')
                need(dict(result.discharged_child_obligations)=={name:tuple(items) for name,items in schema['reported_relations_discharged_child_obligations'].items()},'I require separately recorded child discharges.')
                need(('four_route_publication_readback_not_checked' in life.obligations)==(route in ROUTES[:4]),'I preserve the standalone raw publication obligation.')
                publication=document.publication;data=base['control']['data'];pub_args=(route,values[8],encode(data['owner_manifest_storage']),encode(data['owner_manifest_readback']),values[-1],1001)
                need(type(publication.verify(*pub_args)) is publication.Result,'I require my real reported publication positive on each route.')
                publication_raw=run.raw('reader/reader_publication.py');guard="_need(type(control) is str and control in ('live','wrong-parent','nonfatal','alarm','forced','held-writer'),'control')"
                previous,edit=variant(publication_raw,publication,'_verify',guard,"_need(type(control) is str and control in ('forced','held-writer'),'control')")
                if route in ROUTES[:4]:exact(lambda:previous(*pub_args),publication._Invalid,reason='control')
                else:need(type(previous(*pub_args)) is publication.Result,'I preserve both original publication routes.')
                sensitivities.append(dict(control=route,reason='six-route publication expansion',old_policy_refuses=route in ROUTES[:4],current_policy_accepts=True,**edit))
                if route=='live':
                    storage=copy.deepcopy(data['owner_manifest_storage']);receipt=copy.deepcopy(data['owner_manifest_readback'])
                    for item in (storage,receipt):item['path']=item['path'].replace('/controls/live/','/controls/foreign/')
                    storage['temporary_path']=storage['temporary_path'].replace('/controls/live/','/controls/foreign/')
                    index=tuple(sorted((path.replace('controls/live/manifest.json','controls/foreign/manifest.json'),size,digest) for path,size,digest in values[-1]));foreign=('foreign',values[8],encode(storage),encode(receipt),index,1001)
                    altered,edit=variant(publication_raw,publication,'_verify',guard,"_need(True,'control')")
                    exact(lambda:publication._verify(*foreign),publication._Invalid,reason='control');need(type(altered(*foreign)) is publication.Result,'I sensitize my exact publication route guard with a foreign-route projection.')
                    sensitivities.append(dict(control='foreign',reason='publication control allowlist',invalid_fixture_only=True,original_refuses=True,guard_disabled_admits=True,**edit))
                observed=[];originals=[(document.roots,'verify',4),(document.capture,'verify',5),(document.publication,'verify',4),(document.raw_lifecycle,'verify',10)]
                from contextlib import ExitStack
                with ExitStack() as stack:
                    for owner,name,index in originals:
                        original=getattr(owner,name)
                        def spy(*a,_fn=original,_index=index,_name=owner.__name__,**kw):observed.append((_name,a[_index]));return _fn(*a,**kw)
                        stack.enter_context(patch.object(owner,name,new=spy))
                    checked=document.verify(*values)
                need(len(observed)==6 and all(index is values[-1] for name,index in observed),'I pass the same original index to every real delegated child.')
                delegations.append(dict(control=route,real_child_calls=len(observed),same_index_object=True,source_uid=1001,controller_pid=100))
                def bad(name,case,reason,publication=False):
                    args=fixtures.arguments(case)
                    if publication:
                        target=document.publication;data=case['control']['data'];pub=(route,args[8],encode(data['owner_manifest_storage']),encode(data['owner_manifest_readback']),args[-1],1001)
                        exact(lambda:target._verify(*pub),target._Invalid,reason=reason)
                    else:exact(lambda:document._verify(*args),document._Invalid,reason=reason)
                    error=exact(lambda:document.verify(*args),document.DocumentRefusal,args=('I refuse my reported control document.',))
                    need(error.__context__ is error.__cause__ is None and error.__suppress_context__ is True,'I redact my document public error.')
                    negatives.append((name,args,reason));rows.append(dict(control=route,name=name,private_reason=reason,direct_refusal=True))
                for section,keys in (('control',schema['outer_keys']),('data',schema['data_keys'])):
                    for key in keys:
                        changed=copy.deepcopy(base);target=changed['control'] if section=='control' else changed['control']['data'];del target[key]
                        bad('missing '+section+' '+key,changed,'control_keys' if section=='control' else 'data_keys')
                    changed=copy.deepcopy(base);target=changed['control'] if section=='control' else changed['control']['data'];target['foreign']=None;bad('extra '+section,changed,'control_keys' if section=='control' else 'data_keys')
                changed=copy.deepcopy(base);changed['control']['prepared_context']['count']=True;bad('prepared bool/int mismatch',changed,'prepared_context')
                changed=copy.deepcopy(base);changed['control']['kind']='foreign';bad('wrong source result kind',changed,'control_kind')
                for key in ('descriptive_raw_report_valid',*document.EXTRAS[route],*document.roots.FALSE):
                    changed=copy.deepcopy(base);changed['control'][key]=True;bad('inflated '+key,changed,'control_claim')
                if route in ('wrong-parent','nonfatal'):
                    changed=copy.deepcopy(base);changed['control']['control']='foreign';bad('wrong identity label',changed,'identity_control')
                    for field,reason in (('fixture_custody','identity_custody_labels'),('references','identity_reference_labels')):
                        changed=copy.deepcopy(base);changed['control']['data'][field]['foreign']={};bad('foreign '+field+' label',changed,reason)
                    label=schema['protocol_labels_in_order'][0];changed=copy.deepcopy(base);ready=copy.deepcopy(changed['control']['data']['references'][label]['ready']);ready['controller']+=1;changed['control']['data']['references'][label]['ready']=ready;bad('mismatched identity ready',changed,'identity_ready')
                elif route!='held-writer':
                    changed=copy.deepcopy(base);ready=copy.deepcopy(changed['control']['data']['ready']);ready['controller']+=1;changed['control']['data']['ready']=ready;bad('mismatched fixture ready',changed,'fixture_ready')
                changed=copy.deepcopy(base);data=changed['control']['data'];label=schema['protocol_labels_in_order'][0]
                protocol=data['fixture_custody'][label]['protocol'] if route in ('wrong-parent','nonfatal') else data['protocol'] if route=='held-writer' else data['fixture_custody']
                protocol['rows' if route=='held-writer' else 'events'][0]['row']['controller']=True;bad('bool controller PID',changed,'controller_pid')
                if route=='wrong-parent':
                    changed=copy.deepcopy(base);changed['control']['data']['fixture_custody']['parent-b']['protocol']['events'][0]['row']['controller']=101;bad('disagreeing identity controller PIDs',changed,'controller_pid_consistency')
                if route in document.BINDINGS:
                    for key,value,reason in (('foreign',None,'contract_keys'),('binding_sha256','0'*64,'contract_values'),('implementation_approved',True,'contract_values'),('native_execution_approved',True,'contract_values')):
                        changed=copy.deepcopy(base);changed['control']['contract'][key]=value;bad('contract '+key,changed,reason)
                for key,value,reason in (('uid',True,'receipt_uid'),('uid',1002,'receipt_uid'),('effective_uid',True,'receipt_effective_uid'),('effective_uid',1002,'receipt_effective_uid'),('gid',-1,'receipt_gid'),('mode',0o100644,'receipt_mode'),('nlink',2,'receipt_nlink'),('inode',124,'source_identity'),('schema',True,'receipt_schema'),('source_host_identity_checked',False,'receipt_flags'),('caller_bytes_checked',False,'receipt_flags'),('zip_readback_checked',True,'receipt_flags')):
                    changed=copy.deepcopy(base);changed['control']['data']['owner_manifest_readback'][key]=value;bad('receipt '+key+' '+repr(value),changed,reason,True)
                for key in document.publication.RECEIPT:
                    changed=copy.deepcopy(base);del changed['control']['data']['owner_manifest_readback'][key];bad('missing receipt '+key,changed,'receipt_keys',True)
                type_variant,type_edit=variant(raw,document,'_child',"_need(type(value) is kind,reason+'_type')","_need(True,reason+'_type')")
                flag_variant,flag_edit=variant(raw,document,'_child',"_need(getattr(value,field.name) is (field.name in true_fields),reason+'_claims')","_need(True,reason+'_claims')")
                protocol_result=result.capture.protocols[0][1]
                typed=(('root',result.root,document.roots.Result,('supplied_inventory_relations_match','root_schema_relations_match')),('capture',result.capture,document.capture.Result,('reported_capture_relations_match','reported_exit_relations_match')),('publication',result.publication,document.publication.Result,('reported_publication_relations_match',)),('protocol',protocol_result,document.capture.protocols.Result,('reported_protocol_bytes_match',)),('lifecycle',life,document.raw_lifecycle.Result,('reported_query_relations_match','reported_retained_order_relations_match')+(('reported_original_finish_request_bound',) if route in ('live','alarm') else ())))
                for label,sample,kind,trues in typed:
                    proxy=types.SimpleNamespace(**{field.name:getattr(sample,field.name) for field in dataclasses.fields(kind)})
                    exact(lambda:document._child(proxy,kind,trues,label),document._Invalid,reason=label+'_type');need(type_variant(proxy,kind,trues,label) is None,'I sensitize my exact child type guard in isolation.')
                    flag=next(field.name for field in dataclasses.fields(kind) if field.type is bool);changed_child=dataclasses.replace(sample,**{flag:not getattr(sample,flag)})
                    exact(lambda:document._child(changed_child,kind,trues,label),document._Invalid,reason=label+'_claims');need(flag_variant(changed_child,kind,trues,label) is None,'I sensitize my child claim guard in isolation.')
                    rows.append(dict(control=route,name='exact typed '+label+' child and flags',private_reason=label+'_type/claims',direct_refusal=True,isolated_helper_guard_sensitivity=True,type_edit=type_edit,flag_edit=flag_edit))
                # These typed-result controls alter only an isolated delegated
                # result; qualified positives always use every real verifier.
                source_result=life;wrong=dataclasses.replace(life,reported_original_finish_request_bound=route not in ('live','alarm'))
                with patch.object(document.raw_lifecycle,'verify',return_value=wrong):exact(lambda:document._verify(*values),document._Invalid,reason='lifecycle_claims')
                rows.append(dict(control=route,name='wrong route-specific original-finish child flag',private_reason='lifecycle_claims',direct_refusal=True))
                changed_child=dataclasses.replace(life,controller_pid=101)
                with patch.object(document.raw_lifecycle,'verify',return_value=changed_child):exact(lambda:document._verify(*values),document._Invalid,reason='lifecycle_consistency')
                changed_frontier=dataclasses.replace(life,unvalidated_data_keys=())
                with patch.object(document.raw_lifecycle,'verify',return_value=changed_frontier):exact(lambda:document._verify(*values),document._Invalid,reason='raw_child_frontier')
                for function,before,after,child,reason in (
                    ('_child',"_need(getattr(value,field.name) is (field.name in true_fields),reason+'_claims')","_need(True,reason+'_claims')",wrong,'lifecycle_claims'),
                    ('_verify',"_need((lifecycle.unvalidated_data_keys,lifecycle.record_only_fields)==(unvalidated,record_only),'raw_child_frontier')","_need(True,'raw_child_frontier')",changed_frontier,'raw_child_frontier')):
                    altered,edit=variant(raw,document,function,before,after)
                    with patch.object(document.raw_lifecycle,'verify',return_value=child):
                        exact(lambda:document._verify(*values),document._Invalid,reason=reason)
                        with patch.object(document,function,new=altered):admitted=document.verify(*values)
                    need(type(admitted) is document.Result and admitted.lifecycle==child,'I require my same invalid child to sensitize only the disabled guard.')
                    sensitivities.append(dict(control=route,reason=reason,invalid_fixture_only=True,original_refuses=True,guard_disabled_admits=True,**edit))
                # I sensitize exact outer schema independently of raw-frontier
                # redundancy: the raw child legitimately ignores outer extras.
                changed=copy.deepcopy(base);changed['control']['foreign']=None;bad_args=fixtures.arguments(changed)
                altered,edit=variant(raw,document,'_verify',"_keys(document,OUTER_KEYS[control],'control_keys')","_keys(document,tuple(OUTER_KEYS[control])+('foreign',),'control_keys')")
                exact(lambda:document._verify(*bad_args),document._Invalid,reason='control_keys');need(type(altered(*bad_args)) is document.Result,'I require my exact outer-schema counterexample.')
                sensitivities.append(dict(control=route,reason='control_keys',invalid_fixture_only=True,original_refuses=True,guard_disabled_admits=True,**edit))
        # I release all direct aliases before using the actual current wrapper.
        for name,args,reason in negatives:
            with monitor.monitored():
                good('document',route);error=exact(lambda:call('document',args),wrapper.DocumentRefusal,args=('I refuse my reported control document.',));need(error.__context__ is error.__cause__ is None,'I retain adopted public redaction.')
        with monitor.monitored():good('document',route);good('raw',route)
    need({r['control'] for r in rows}==set(ROUTES) and len(sensitivities)==25 and len(delegations)==6,'I require my six-route document-control census.')
    return dict(controls=rows,sensitivities=sensitivities,real_delegations=delegations,fixture_values_are_fixed=True,full_control_semantics_checked=False,native_execution=False,independent_full_reader_checked=False,whole_main_approved=False,release_accepted=False)
