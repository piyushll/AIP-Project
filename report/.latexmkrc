$pdflatex = 'pdflatex -synctex=1 -interaction=nonstopmode -file-line-error %O %S';
$bibtex = 'bibtex %O %B';
$pdf_mode = 1;
$bibtex_use = 2;
$clean_ext = 'aux bbl blg idx ind lof lot out toc acn acr alg glg glo gls ist fls log fdb_latexmk synctex.gz';
@default_files = ('main.tex'); 