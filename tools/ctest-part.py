#!/usr/bin/env python3
"""Print the ``ctest -I`` selection of one CI job when the suites run in groups.

Usage: tools/ctest-part.py <build-dir> <part> <parts>

The 1-, 2- and 4-rank entries of a suite (``declib_tests_np1/Contract/3of8``,
``declib_tests_np2/Contract/3of8``, ...) form one group, and every group runs
in one job: group ``g`` (counted from 0 in the order CTest lists the entries)
goes to job ``g % parts + 1``. The weekly compiled run uses it with
``-DDECLIB_TEST_KERNELS=compiled``, where the 2- and 4-rank entries wait for
the 1-rank one (DEPENDS): they generate the same kernels, so they find them in
the job's kernel cache instead of compiling them again.
"""
import re
import subprocess
import sys


def main() -> int:
    build, part, parts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    listing = subprocess.run(["ctest", "--test-dir", build, "-N"], check=True, capture_output=True,
                             text=True).stdout
    groups: dict[str, list[int]] = {}
    for number, name in re.findall(r"Test +#(\d+): (\S+)", listing):
        groups.setdefault(re.sub(r"_np\d+", "", name), []).append(int(number))
    chosen = sorted(n for g, numbers in enumerate(groups.values()) if g % parts == part - 1 for n in numbers)
    if not chosen:
        print(f"part {part} of {parts} has no tests", file=sys.stderr)
        return 1
    # Start, end and stride 0 select no range: only the numbers that follow.
    print(",".join(["0", "0", "0"] + [str(n) for n in chosen]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
