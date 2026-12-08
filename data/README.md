# Private data folder

Everything in `data/` except this file is git-ignored. Obtain the files from the project team (Deltares) and place them as follows:

```
data/
  ExpirementalAgent/        (spelling is intentional; the code uses this name)
    Alldata.xlsx
    Combined spreadsheet_bee_v11.xlsx   laboratory experiment database
    EWGIE_2018_databases.pdf
    Terminology list_new.docx
    skills.md                           lab-database skill appended to the Experimental prompt
  Modelling agent/
    05_Sellmeijer.pdf
    0077_Schmertmann 2000.pdf
  Physics agent/
    *.pdf, *.docx                       Kennis voor Keringen piping reports, theses and papers
```

After adding files, build the evidence indexes (they are cached in `.cache/`, also git-ignored).
