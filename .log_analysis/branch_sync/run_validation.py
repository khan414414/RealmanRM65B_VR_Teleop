import contextlib,io,json,sys,unittest
from pathlib import Path
root=Path.cwd()
sys.path.insert(0,str(root))
output=io.StringIO()
with contextlib.redirect_stdout(output),contextlib.redirect_stderr(output):
    suite=unittest.defaultTestLoader.discover(str(root/"tests"),top_level_dir=str(root/"tests"))
    result=unittest.TextTestRunner(stream=output,verbosity=1).run(suite)
report={"total":result.testsRun,"passed":result.testsRun-len(result.failures)-len(result.errors)-len(result.skipped),"failures":[x.id() for x,_ in result.failures],"errors":[x.id() for x,_ in result.errors],"skipped":len(result.skipped)}
path=Path(sys.argv[1])
path.write_text(json.dumps(report,indent=2),encoding="utf-8")
path.with_suffix(".txt").write_text(output.getvalue(),encoding="utf-8")
print(json.dumps(report,indent=2))
