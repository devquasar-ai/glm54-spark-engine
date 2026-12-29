#!/bin/bash
# Says whether the sources differ from commit REV (default HEAD) in comments only: the code of every changed C++, CUDA, Rust
# and Python file is compared with its comments (Python: docstrings too) and white space taken out. Exit status 1: code differs.
#   tools/comments_only.sh [REV]
set -u
cd "$(dirname "$0")/.."; REV=${1:-HEAD}; BAD=0; N=0; T=$(mktemp); trap 'rm -f "$T"' EXIT
code() {  # stdin: a source file; $1 its name
  case $1 in
    *.py) python3 -I -c 'import ast,sys
t=ast.parse(sys.stdin.read())
for n in ast.walk(t):
    b=getattr(n,"body",None)
    if isinstance(b,list) and b and isinstance(b[0],ast.Expr) and isinstance(getattr(b[0],"value",None),ast.Constant) and isinstance(b[0].value.value,str): b[0].value.value=""
print(ast.dump(t))' ;;
    *) gcc -x c++ -fpreprocessed -dD -E -P -w - 2>/dev/null | tr -d ' \t\n' ;;
  esac 2> /dev/null
}
while read -r f; do
  [ -f "$f" ] || { echo "removed: $f"; BAD=1; continue; }
  N=$((N + 1)); a=$(git show "$REV:$f" | code "$f" | sha256sum); b=$(code "$f" < "$f" | tee >(wc -c > "$T") | sha256sum)
  [ "$a" = "$b" ] || { echo "code differs: $f"; BAD=1; }
  sleep 0.01; [ "$(cat "$T")" -gt 20 ] || { echo "cannot read: $f"; BAD=1; }
done < <(git diff --name-only --diff-filter=MD "$REV" -- '*.cpp' '*.h' '*.cu' '*.cuh' '*.inc' '*.rs' '*.py')
echo "$N changed files compared with $REV"; exit $BAD
