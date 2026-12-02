"""I test raw-evidence refusals; I execute no retained product or collector."""
from pathlib import Path
import copy,importlib.util,json,sys,tempfile,unittest,zipfile

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('reader',HERE/'read-currentcpu.py')
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
DATA=Path(sys.argv.pop(1)).resolve()
PREFIX='.test_output/shadow-completion-diagnostic/'
with zipfile.ZipFile(DATA/'darwin-currentcpu-15587526412.zip') as archive:
    ROWS=[json.loads(line) for line in archive.read(PREFIX+'cpu.jsonl').decode().splitlines()]
    EVENTS=reader.decode_phases(archive.read(PREFIX+'command.stderr').decode())
    RESULT=json.loads(archive.read(PREFIX+'result.json'))

class Controls(unittest.TestCase):
    def test_actual_tail_and_phases(self):
        self.assertEqual(len(reader.verify_exit_tail(ROWS,EVENTS,8298,13580)),6)
        self.assertEqual(reader.phases(EVENTS,RESULT)['child_pid'],13580)

    def test_tail_refusals(self):
        def failed_before_flush(rows): rows[-4]['before_ns']=497000000000
        def changed_start(rows): rows[-4]['start_absolute']+=1
        def missing_exit(rows): rows[-4]['exit_absolute']=0
        def wrong_error(rows): rows[-4]['bsd_errno']=1
        def wrong_pid(rows): rows[-4]['pid']=999
        def live_row_is_zombie(rows): rows[1]['zombie']=True
        def live_row_has_exit(rows): rows[1]['exit_absolute']=123
        def changed_final_counter(rows): rows[-4]['user_time']+=1
        def missing_tail(rows): rows[:]=[r for r in rows if r['event']!='sample' or r['bsd_result']>0]
        for edit in [failed_before_flush,changed_start,missing_exit,wrong_error,wrong_pid,
                     live_row_is_zombie,live_row_has_exit,changed_final_counter,missing_tail]:
            with self.subTest(edit=edit.__name__):
                rows=copy.deepcopy(ROWS);edit(rows)
                with self.assertRaises(AssertionError):reader.verify_exit_tail(rows,EVENTS,8298,13580)

    def test_original_phase_refusals(self):
        for field,value in [('pid',999),('clock_ok',False)]:
            events=copy.deepcopy(EVENTS);events[0][field]=value
            with self.assertRaises(AssertionError):reader.phases(events,RESULT)
        with self.assertRaises(AssertionError):reader.phases(EVENTS[1:],RESULT)

    def test_changed_api_refuses_before_archive(self):
        with tempfile.TemporaryDirectory(dir=DATA) as temporary:
            q=Path(temporary)
            for name in reader.API_PINS:(q/name).write_bytes((DATA/name).read_bytes())
            name='currentcpu-run-api.json';(q/name).write_bytes((q/name).read_bytes()+b' ')
            with self.assertRaises(AssertionError):reader.read(Path('/nonexistent-repo'),q)

if __name__=='__main__':unittest.main(verbosity=2)
