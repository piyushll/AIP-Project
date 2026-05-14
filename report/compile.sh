#!/bin/bash

# Simple script to compile the LaTeX report with all necessary steps

echo "Compiling LaTeX report..."

# Check if we have latexmk available
if command -v latexmk &> /dev/null; then
    echo "Using latexmk for compilation..."
    latexmk -pdf main.tex
else
    echo "latexmk not found, using traditional compilation workflow..."
    echo "TIP: To install latexmk for easier compilation:"
    echo "  - Ubuntu/Debian: sudo apt-get install latexmk"
    echo "  - Fedora/RHEL: sudo dnf install latexmk"
    echo "  - macOS (with Homebrew): brew install latexmk"
    echo "  - Windows: Usually included with MiKTeX and TeXLive distributions"
    echo ""
    echo "Continuing with traditional workflow (may take a moment)..."
    
    # First run of pdflatex
    pdflatex main.tex
    
    # Run bibtex for references
    bibtex main
    
    # Second run of pdflatex to incorporate references
    pdflatex main.tex
    
    # Final run of pdflatex to resolve all references
    pdflatex main.tex
fi

# Check if compilation was successful
if [ -f "main.pdf" ]; then
    echo "Compilation successful! Report is available as main.pdf"
    # Get file size and display it
    if command -v stat &> /dev/null; then
        filesize=$(stat -c%s "main.pdf")
        echo "PDF size: $(numfmt --to=iec-i --suffix=B $filesize)"
    elif command -v wc &> /dev/null; then
        filesize=$(wc -c < "main.pdf")
        echo "PDF size: $filesize bytes"
    fi
else
    echo "Compilation failed. Please check the log files for errors."
    exit 1
fi 