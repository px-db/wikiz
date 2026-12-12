RM	= rm -f
TAR	= tar
TEX	= platex
BIBTEX	= bibtex
DVIPS	= dvips
PSNUP	= psnup
DVIPDFM = dvipdfmx

TARGETS = dvi

all:	$(TARGETS)

commit:
	cvs commit

update:
	cvs update

clean:
	$(RM) *.aux *.log *.dvi *.toc *.bbl *.blg main.ps main.pdf *.out

dvi:
	$(TEX) main.tex
	$(BIBTEX) main
	$(TEX) main.tex
	$(TEX) main.tex

ps: dvi
	$(DVIPS) main.dvi -o main.ps

pdf: dvi
	$(DVIPDFM) -f ipa.map main.dvi

print: ps
	$(PSNUP) -2 main.ps | lpr
