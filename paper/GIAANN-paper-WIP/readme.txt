sudo apt update
sudo apt install texlive-full latexmk inkscape
latexmk -pdf -shell-escape -halt-on-error -g main.tex
