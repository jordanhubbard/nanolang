"""I catalog original Python source without importing or executing its tests."""
import ast,hashlib,json
from pathlib import Path
sha=lambda data:hashlib.sha256(data).hexdigest()
def collect(ROOT,inventory,manifest,bindings):
    canonical={r['path']:r for r in manifest['files']}
    pending=list(inventory['module_sources']);modules={};records={};new_bindings={}
    def path_for(module):
     for suffix in ['.py','/__init__.py']:
      p=ROOT/(module.replace('.','/')+suffix)
      if p.is_file():return p
     return None
    while pending:
     module=pending.pop()
     if module in modules:continue
     path=path_for(module)
     if path is None:continue
     data=path.read_bytes();relative=path.relative_to(ROOT).as_posix();key='current/'+relative
     if key in canonical:
      assert sha(data)==canonical[key]['sha256'],relative
     else:
      binding=bindings[relative];assert sha(data)==binding['sha256']and len(data)==binding['bytes'],relative
      assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==binding['blob'],relative
      new_bindings[relative]=binding
     text=data.decode();tree=ast.parse(text);imports=[]
     for n in ast.walk(tree):
      if isinstance(n,ast.Import):imports.extend(a.name for a in n.names if a.name.startswith(('tests.','scripts.')))
      elif isinstance(n,ast.ImportFrom)and n.module and n.module.split('.')[0]in ('tests','scripts'):
       imports.extend([n.module]+[n.module+'.'+a.name for a in n.names if path_for(n.module+'.'+a.name)])
     pending.extend(name for name in imports if path_for(name))
     lines=text.splitlines(keepends=True);scopes={id(tree):module}
     def walk(n,scope):
      if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):scope=scope+'.'+n.name
      scopes[id(n)]=scope
      for child in ast.iter_child_nodes(n):walk(child,scope)
     walk(tree,module)
     controls=[];definitions=[]
     for n in ast.walk(tree):
      row={'line':getattr(n,'lineno',0),'scope':scopes[id(n)]}
      if isinstance(n,(ast.For,ast.AsyncFor)):row.update(kind='loop',target=ast.unparse(n.target),iterable=ast.unparse(n.iter))
      elif isinstance(n,ast.While):row.update(kind='while',predicate=ast.unparse(n.test))
      elif isinstance(n,ast.If):row.update(kind='branch',predicate=ast.unparse(n.test))
      elif isinstance(n,ast.Call):
       function=ast.unparse(n.func)
       if function.endswith(('.subTest','.skipTest','.SkipTest','.skipIf','.skipUnless'))or function in ('unittest.skip','unittest.skipIf','unittest.skipUnless'):
        row.update(kind='subcase-or-skip',expression=ast.unparse(n))
       elif 'environ'in function or function.endswith('.getenv'):
        row.update(kind='environment',expression=ast.unparse(n))
       elif any(k.arg in ('timeout','timeout_seconds')for k in n.keywords)or function.endswith('_compile_timeout'):
        row.update(kind='command-budget',function=function,arguments=[ast.unparse(k)for k in n.keywords if k.arg in ('timeout','timeout_seconds','default')])
       else:continue
      elif isinstance(n,ast.Subscript)and 'environ'in ast.unparse(n.value):row.update(kind='environment',expression=ast.unparse(n))
      else:continue
      controls.append(row)
     for n in ast.walk(tree):
      if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
       start=min([n.lineno]+[d.lineno for d in n.decorator_list]);raw=''.join(lines[start-1:n.end_lineno]).encode()
       row={'scope':scopes[id(n)],'line':start,'end_line':n.end_lineno,'source_sha256':sha(raw),'decorators':[ast.unparse(d)for d in n.decorator_list]}
       if isinstance(n,ast.ClassDef):row['bases']=[ast.unparse(b)for b in n.bases];row['bindings']=[ast.unparse(b)for b in n.body if isinstance(b,(ast.Assign,ast.AnnAssign))]
       else:row['arguments']=ast.unparse(n.args)
       definitions.append(row)
     modules[module]={'path':relative,'sha256':sha(data),'imports':sorted(set(imports)),'definitions':sorted(definitions,key=lambda r:(r['line'],r['scope'])),'controls':sorted(controls,key=lambda r:(r['line'],r['kind']))}
     records[relative]=data
    methods={}
    for module,rows in inventory['discovery']['methods'].items():
     for row in rows:
      path=ROOT/row['defined_in'];data=path.read_bytes();key='current/'+row['defined_in'];assert key in canonical and sha(data)==canonical[key]['sha256']
      text=data.decode();needle=row['method_source'];assert sha(needle.encode())==row['method_sha256'];assert text.count(needle)==1,row['id'];line=text[:text.index(needle)].count('\n')+1
      records[row['defined_in']]=data
      methods[row['id']]={'defined_in':row['defined_in'],'definition_line':line,'method_sha256':row['method_sha256'],'file_sha256':row['file_sha256'],'skip_at_frozen_discovery':row['skip_at_discovery'],'skip_reason':row['skip_reason'],'execution_observed':False}
    assert len(methods)==416
    catalog={'schema':'nanolang/source-acceptance-static-catalog@1','qualification':False,'m1_3_complete':False,'tests_imported_or_executed':False,'original_census_manifest_sha256':'b888a6999e3b1298ce0bd6b8ca06096b29cfa98ea33aed203016fc947521f5b9','methods':methods,'modules':dict(sorted(modules.items())),'recovered_helper_bindings':dict(sorted(new_bindings.items())),'subcase_count':'I retain source expressions and helper bodies; I do not infer runtime cardinalities or passes.','dynamic_dispatch':'I retain complete imported repository module sources, not a claim that arbitrary dynamic calls are statically resolved.'}
    return catalog,records
