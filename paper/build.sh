set -e
cd /home/claude/qc
rm -f mdw/*.md
for f in md/*.md; do sed 's/^@@NS@@$/```{=latex}\n\\Needspace{11\\baselineskip}\n```\n/' $f > mdw/$(basename $f); done; python3 autowidth.py mdw/*.md
for f in s1 s2 s3 s4 s5 s6 refs appendix_a; do cat mdw/$f.md; printf '\n\n'; done > paper_body.md
pandoc paper_body.md -o paper.tex -s --number-sections --no-highlight --columns=30 --toc-depth=2 -V documentclass=article -V fontsize=11pt -V papersize=a4 -V geometry:margin=26mm -V colorlinks=true -H header.tex -B before.tex
pdflatex -interaction=nonstopmode paper.tex >/tmp/qc1.log 2>&1 || true
pdflatex -interaction=nonstopmode paper.tex >/tmp/qc2.log 2>&1 || true
grep -E "^!|Undefined" /tmp/qc2.log | head -15
pdfinfo paper.pdf | grep Pages
