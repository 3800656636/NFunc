from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from nfunc.models._data import arrays
from nfunc.models.c99 import emit


def find_cc():
    for name in ("gcc", "clang", "cc"):
        path = shutil.which(name)
        if path is not None:
            try:
                check = subprocess.run([path, "--version"], timeout=10, capture_output=True)
            except OSError:
                continue  # Installed, but the current OS or sandbox cannot launch this toolchain.
            if check.returncode == 0:
                return path
    return None


DRIVER = r"""
#include <stdio.h>
#include "nfunc.h"
int main(void) {
    double b[6], value;
    int mode;
    while (scanf("%d%lf%lf%lf%lf%lf%lf%lf",&mode,b,b+1,b+2,b+3,b+4,b+5,&value)==8) {
        if (!mode) printf("%d\n",nf_tip(b,value));
        else {
            nf_force_result p=nf_plan_checked(b,value);
            nf_force_result t=nf_critical_force_checked(b);
            printf("%d %.17g %d %.17g\n",p.valid,p.force,t.valid,t.force);
        }
    }
    return 0;
}
"""


class NativeTest(unittest.TestCase):
    def test_bad_binding(self):
        with self.assertRaises(ValueError):
            emit("unused.h", tip="external")

    def test_c99_replay(self):
        compiler = find_cc()
        if compiler is None:
            self.skipTest("No runnable gcc, clang, or cc toolchain in the current environment")
        f = arrays("fixtures.npz")
        queries = np.column_stack((f["body"], f["wire"]))
        rows = [str(mode) + " " + " ".join(format(x, ".17g") for x in row)
                for mode, data in enumerate((f["pairs"], queries)) for row in data]
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            emit(tmp / "nfunc.h")
            (tmp / "driver.c").write_text(DRIVER, encoding="ascii")
            subprocess.run([compiler, "-O2", "-std=c99", "driver.c", "-lm", "-o", "check.exe"],
                           cwd=tmp, check=True, timeout=90)
            out = subprocess.run([str(tmp / "check.exe")], input="\n".join(rows) + "\n",
                                 cwd=tmp, text=True, check=True, capture_output=True,
                                 timeout=90).stdout.splitlines()
        n = len(f["pairs"])
        np.testing.assert_array_equal(np.asarray(out[:n], dtype=int), f["native_B"])
        plan_ok, plan, critical_ok, critical = np.array([r.split() for r in out[n:]], dtype=float).T
        np.testing.assert_array_equal(np.isfinite(f["plan"]), plan_ok)
        np.testing.assert_allclose(np.nan_to_num(f["plan"]), plan, rtol=0, atol=1e-6)
        np.testing.assert_array_equal(np.isfinite(f["force_B"]), critical_ok)
        np.testing.assert_allclose(f["force_B"], critical, rtol=0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
