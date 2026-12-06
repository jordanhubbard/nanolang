"""I seal scoped source-review receipts without claiming actual main acceptance."""
import hashlib,json
from pathlib import Path
B=Path(__file__).resolve().parent;R=Path.cwd();CHECKS=[]
def sha(raw):return hashlib.sha256(raw).hexdigest()
def load(name):return json.loads((B/name).read_bytes())
def need(value,label):
    if not value:raise RuntimeError('I refuse '+label+'.')
    CHECKS.append(label)
def main():
    readback=load('whole-main-renewed-readback-invocation.json');need(readback['exit_code']==0 and readback['stderr_bytes']==0 and readback['sources_unchanged'] is True and readback['source_before_sha256']==readback['source_after_sha256'],'actual static readback reproduction exit/source seal')
    for name,d in readback['source_after_sha256'].items():need(sha((R/name).read_bytes())==d,'retained readback input '+name)
    need(readback['expected_output_file_sha256']==readback['output_file_sha256']==sha((B/'whole-main-renewed-readback.json').read_bytes()),'same initial and reproduced output-file SHA')
    for stream,suffix in [('stdout','stdout.json'),('stderr','stderr.txt')]:
        raw=(B/('whole-main-renewed-readback.'+suffix)).read_bytes();need(len(raw)==readback[stream+'_bytes'] and sha(raw)==readback[stream+'_sha256'],'actual readback stream '+stream)
    report=load('whole-main-renewed-readback.json');need(report['checks']==389 and report['verdicts']=={'fatal-contract-review':'approve','whole-main-renewed':'approve'} and report['whole_main_source_approved'] is True,'actual scoped review/readback results')
    need(all(report[k] is False for k in ('runtime_source_edited','target_definition_executed','whole_main_runtime_approved','native_accepted','release_accepted')),'source-only readback boundaries')
    extra={}
    for n in ('fatal-contract-decision.md','fatal-contract-final-seal.json','whole-main-renewed-checkpoint.md','whole-main-renewed-readback.json','whole-main-renewed-readback-invocation.json','whole-main-renewed-readback.stdout.json','whole-main-renewed-readback.stderr.txt','seal_whole_main_renewed.py'):
        raw=(B/n).read_bytes();extra[n]=dict(bytes=len(raw),sha256=sha(raw))
    raw=(R/'docs/ROADMAP.md').read_bytes();extra['docs/ROADMAP.md']=dict(bytes=len(raw),sha256=sha(raw))
    result=dict(kind='scoped_primary_path_source_review_final_seal_no_target_execution',checks=len(CHECKS),check_labels=CHECKS,readback_checks=389,fatal_contract_static_comparisons=140,fatal_contract_review_inputs=134,renewed_review_inputs=142,readback_input_hashes=readback['source_after_sha256'],additional=extra,source_audit_scope='Only the explicitly inspected entry-to-publication path; support/decoder/sampler internals named unread by the actual review remain pending.',runtime_source_edited=False,target_definition_executed=False,whole_main_approved=False,whole_main_runtime_approved=False,native_accepted=False,release_accepted=False,open_gates=['explicitly unread support/decoder/sampler source interfaces and internals','actual complete main/caller/import/producer/serialization/size/cost/concurrency','trusted outer success and complete independent reader/ready/ZIP/artifact closure','private failed Git-capture retention and outer privacy/cleanup policy','real fatal/abandoned child/signal/FD/kernel/process group/host/SDK/stdlib/launcher/config/transitive tool behavior','full5.1/all55commitments33/20/1/1/allthree#1322/original9d/failed-provider/Puck ownership/original assertions/deadlines/fixtures/platform/security/release'])
    (B/'whole-main-renewed-final-seal.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('check_labels','readback_input_hashes','additional','open_gates','source_audit_scope')},sort_keys=True))
if __name__=='__main__':main()
