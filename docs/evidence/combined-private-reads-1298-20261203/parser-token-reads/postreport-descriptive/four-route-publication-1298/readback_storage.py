"""I check serialized allocation admissions; I perform no filesystem operation."""
import datetime,json
from pathlib import PurePosixPath

STAGES=('source-model','baseline-clock','baseline-entry','baseline-selector','adopted-api-startup')
MODES=('py315-normal','py315-optimized','py312-normal','py312-optimized')
ADMISSION_KEYS=frozenset(('kind','path','volume','sampled_at','monotonic_ns','required_f_favail_strictly_greater_than','admitted','allocation_completed','existing_parent','volume_device','target_device','volume_f_favail','target_f_favail','volume_f_bavail','target_f_bavail','volume_f_frsize','target_f_frsize','allocation_finished_ns'))

def canonical(value):return json.dumps(value,sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(',',':'))
def integer(value,minimum=0):return type(value) is int and value>=minimum
def path(value,check):
 check(type(value) is str and value==str(PurePosixPath(value)) and PurePosixPath(value).is_absolute() and '..' not in PurePosixPath(value).parts,'I require a canonical absolute serialized allocation path.');return PurePosixPath(value)

def audit(collection,reservation,admission_files,cfg,label,evidence_directory,check):
 check(type(label) is str and label.isascii() and label.isalnum() and len(label)<=128,'I require my bounded attributed cohort label.')
 volume=path(cfg['workspace_volume'],check);artifact_base=path(cfg['artifact_root'],check);temporary_base=path(cfg['temporary_root'],check);directory=path(evidence_directory,check)
 check(artifact_base!=temporary_base and artifact_base.is_relative_to(volume) and temporary_base.is_relative_to(volume) and not artifact_base.is_relative_to(temporary_base) and not temporary_base.is_relative_to(artifact_base),'I require separate exact reviewed volume roots.');root=artifact_base/label;temporary=temporary_base/label
 check(collection['kind']=='fourpub1352_fixed_collection' and collection['complete'] is True and type(collection['retries']) is int and collection['retries']==0 and collection['artifact_root']==str(root) and collection['temporary_root']==str(temporary),'I require the actual complete unretried volume-backed cohort.')
 check(cfg['stages']==collection['stages']==list(STAGES) and [m['name'] for m in cfg['modes']]==list(MODES) and collection['worker_count']==20 and collection['startup_child_count']==16 and collection['worker_seconds']==180,'I preserve my reviewed stage order and original mode/worker/startup/deadline contract.')
 expected=[('exclusive-permanent-reservation',directory/'collection-reservation-1354b.json'),('artifact-cohort-root',root),('temporary-cohort-root',temporary)]
 worker_order=[]
 for stage in STAGES:
  for mode in MODES:
   name=stage+'-'+mode;worker_order.append((stage,mode));worker=root/name;tmp=temporary/name
   expected.extend((('worker-artifact-directory',worker),('worker-temporary-directory',tmp),('worker-pipe-stdout',worker/'stdout.bin'),('worker-pipe-stderr',worker/'stderr.bin'),('worker-launch',worker)))
 check([(r['stage'],r['mode']) for r in collection['records']]==worker_order,'I require all twenty workers once in the original order.')
 rows=collection['storage_admissions'];check(type(rows) is list and len(rows)==len(expected)==103,'I require every actual allocation admission exactly once.');check(type(admission_files) is dict and set(admission_files)=={'admission-%03d.json'%n for n in range(103)},'I require exactly103immutable admission files from the artifact directory.')
 previous_finish=-1;stable=[]
 for n,(row,(kind,target)) in enumerate(zip(rows,expected)):
  check(type(row) is dict and set(row)==ADMISSION_KEYS and canonical(admission_files['admission-%03d.json'%n])==canonical(row),'I bind each terminal admission to its actual immutable metadata file.')
  check(row['kind']==kind and row['path']==str(target) and row['volume']==str(volume) and row['admitted'] is True and row['allocation_completed'] is True,'I require each exact ordered successful allocation.')
  check(integer(row['required_f_favail_strictly_greater_than']) and row['required_f_favail_strictly_greater_than']==1000 and integer(row['volume_f_favail'],1001) and integer(row['target_f_favail'],1001),'I recompute the strict inode floor on both actual recorded filesystems.')
  check(integer(row['monotonic_ns']) and integer(row['allocation_finished_ns']) and previous_finish<=row['monotonic_ns']<=row['allocation_finished_ns'],'I require each immediate admission to precede its own allocation completion in global order.');previous_finish=row['allocation_finished_ns']
  check(type(row['sampled_at']) is str,'I require a typed allocation sample time.');sample=datetime.datetime.fromisoformat(row['sampled_at']);check(sample.tzinfo is not None and sample.utcoffset()==datetime.timedelta(0),'I retain an actual UTC allocation sample.')
  check(all(integer(row[k]) for k in ('volume_device','target_device')) and all(type(row[k]) is int for k in ('volume_f_bavail','target_f_bavail')) and all(integer(row[k],1) for k in ('volume_f_frsize','target_f_frsize')),'I retain exact typed device and diagnostic free-space values without inventing a byte floor.')
  parent=path(row['existing_parent'],check)
  if kind in ('artifact-cohort-root','temporary-cohort-root'):check(target.parent.is_relative_to(parent) and parent.is_relative_to(volume),'I bind initial allocation to an ancestor on the reviewed volume.')
  else:check(parent==(target if kind=='worker-launch' else target.parent),'I bind each existing actual allocation directory.')
  if kind!='exclusive-permanent-reservation':check(target.is_relative_to(volume) and row['target_device']==row['volume_device'],'I require every artifact/TMP/pipe/launch allocation on the actual recorded volume device.')
  stable.append(dict(ordinal=n,kind=kind,strict_inode_floor_satisfied=True,allocation_completed=True,requires_target_on_volume=kind!='exclusive-permanent-reservation'))
 keys={'kind','label','review_invocation_sha256','configuration_sha256','artifact_root','temporary_root','admission','retry_allowed'};check(type(reservation) is dict and set(reservation)==keys,'I require the exact permanent exclusive reservation schema.')
 check(reservation['kind']=='fourpub1352_single_reservation' and reservation['label']==label and reservation['review_invocation_sha256']==collection['review_invocation_sha256'] and reservation['configuration_sha256']==collection['configuration_sha256'] and reservation['artifact_root']==str(root) and reservation['temporary_root']==str(temporary) and reservation['retry_allowed'] is False,'I bind my single permanent reservation to the reviewed cohort identity.')
 original=dict(rows[0]);original.pop('allocation_finished_ns');original['allocation_completed']=False;check(canonical(reservation['admission'])==canonical(original),'I retain the actual admission sampled before my exclusive reservation write, without relabeling it a completed allocation.')
 return dict(admissions=stable,admission_count=103,workers=20,startup_children=16,storage_samples_are_serialized_observations=True,independent_past_mount_authentication=False,collector_or_worker_replayed=False,native_execution=False,whole_main_approved=False,release_accepted=False)
