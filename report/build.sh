#!/bin/sh
# Compile the report from the root of the repository: sh report/build.sh
export TEXINPUTS="report:" BIBINPUTS="report:"
for step in 1 2 3; do
  pdflatex -interaction=nonstopmode -output-directory report report.tex > /dev/null
  [ $step = 1 ] && bibtex report/report > /dev/null
done
mv report/report.pdf report.pdf
rm -f report/report.aux report/report.bbl report/report.blg report/report.out
