# Agentic Piping Roundtable

An evidence-grounded prototype for reviewing backward erosion piping cases with independent Experimental, Physics, and Sellmeijer-focused Modelling specialists, followed by a synthesis pass.

## Setup

Data and credentials are **private and never committed**: `.env`, `data/`, `.cache/`, `case.json` and run outputs are git-ignored.

1. **Python 3.11+** and a clone of this repository.
2. Create the environment and install (the `deep` extra is the LangChain Deep Agents engine, `app` the Streamlit UI):

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -e ".[deep,app,test]"
Copy-Item .env.example .env
```

3. **Keys:** edit `.env` (never commit it). Ask the project owner for an Azure OpenAI resource with a chat deployment and an embeddings deployment, and set `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT_NAME` (chat), `AZURE_OPENAI_DEPLOYMENT_EMBEDDINGS` and `AZURE_OPENAI_API_VERSION`. Optional settings are documented in `.env.example`. Existing environment variables take precedence over `.env`. For Kubernetes, `create-k8s-secrets.sh` turns `.env` into cluster secrets.
4. **Data:** copy the private source documents and laboratory workbook into `data/` as described in [data/README.md](data/README.md).
5. **Check and index:**

```powershell
python .\test_azure_embeddings.py     # verifies Azure credentials, prints no secrets
agentic-piping inspect-data           # checks the lab workbook, no model call
```

   Then build the per-specialist evidence indexes (`agentic_piping.index_experimental`, `index_physics`, `index_modelling`, e.g. `python -m agentic_piping.index_physics`); they are stored in `.cache/` and reused.
6. **Case:** copy `case.example.json` to `case.json` and fill in your own sourced values.
7. **Run:** `agentic-piping roundtable .\case.json --engine deep` or `streamlit run src/agentic_piping/app.py`.

## How it works (concepts)

- **Which round-table tool?** It is a purpose-built roundtable, not an off-the-shelf product. The default engine is the [LangChain Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview) harness (built on LangGraph) running a chat model on **Azure OpenAI** (deployment set in `.env`); embeddings come from an Azure OpenAI embeddings deployment. A director agent delegates to three specialist subagents. The `legacy` engine does the same with a fixed pipeline on the OpenAI SDK.
- **Roles:** the *Experimental* specialist reads the laboratory test database, the *Physics* specialist the physics literature, and the *Modelling* specialist the Sellmeijer rule and extrapolation. A neutral *Director* plans, asks follow-up questions, writes the synthesis and proposes correction factors.
- **Evidence retrieval (RAG):** documents are chunked, embedded and stored in FAISS, combined with BM25 keyword search; each specialist only searches its own index and cites source and page.
- **Instructions to the AI:** the complete set of prompts (shared objective, expert role, each specialist, director, synthesis, correction factors, deep-engine workflow and the lab-database skill) is in [AGENT_PROMPTS.md](AGENT_PROMPTS.md).
- **Output:** a distribution of the critical gradient Hc/L for piping progression (Sellmeijer baseline x correction factors, Monte Carlo), plus lessons learned; see *Objective and Output* below.

## Inspect Experimental Data

This command does not call OpenAI:

```powershell
agentic-piping inspect-data
```

It reports source row counts, duplicate measurement keys, and incomplete conductivity coverage. Workbook values and Excel formula provenance are retained by the loader.

## Case Input

Create a JSON file with one section per profile section. Each field contains zero or more sourced observations; an empty list means no value was supplied. For equation [3], provide all eight inputs below. Supported units are `m` for lengths, `m` or `mm` for `d70`, `m2`/`m^2`/`m²` for intrinsic permeability, `N/m3` or `kN/m3` for unit weights, `deg`/`degree`/`degrees`/`°` for the bedding angle, and `-`/`[-]`/`1` for dimensionless `η`.

```json
{
  "case_id": "example-section",
  "sections": [
    {
      "section_id": "S1",
      "inputs": {
        "geometry.seepage_length": [
          {"value": 15.0, "unit": "m", "source": "profile-survey.pdf", "location": "page 3"}
        ],
        "geometry.sand_layer_thickness": [
          {"value": 2.0, "unit": "m", "source": "borehole-report.pdf", "location": "page 8"}
        ],
        "soil.d70": [
          {"value": 0.208, "unit": "mm", "source": "gradation-test.pdf", "location": "table 2"}
        ],
        "soil.intrinsic_permeability": [
          {"value": 1.0e-11, "unit": "m^2", "source": "lab-report.pdf", "location": "page 12"}
        ],
        "model.resistance_coefficient_eta": [
          {"value": 0.25, "unit": "[-]", "source": "model-basis.pdf", "location": "page 4"}
        ],
        "soil.submerged_particle_unit_weight": [
          {"value": 9.0, "unit": "kN/m3", "source": "soil-report.pdf", "location": "page 6"}
        ],
        "hydraulic.water_unit_weight": [
          {"value": 9.81, "unit": "kN/m3", "source": "hydraulic-report.pdf", "location": "page 2"}
        ],
        "soil.bedding_angle": [
          {"value": 37.0, "unit": "deg", "source": "test-report.pdf", "location": "page 10"}
        ]
      }
    }
  ]
}
```

Run the roundtable and write an auditable JSON report:

```powershell
agentic-piping roundtable .\case.json --output .\reports\case-review.json
```

## Knowledge Retrieval

To check Azure embeddings without parsing documents or building an index, run:

```powershell
.\venv\Scripts\python.exe .\test_azure_embeddings.py
```

The script reads `.env`, sends one short synthetic sample to Azure, and reports the vector dimension or an HTTP/connection error. Existing environment variables take precedence over `.env`. It does not print credentials or embedding values, and returns a nonzero exit code on failure.

PDF and DOCX sources are converted and structurally chunked with Docling. Extracted chunk text is sent to the configured Azure embeddings deployment; the resulting normalized vectors and citation metadata are stored in a local FAISS index under `.cache/evidence-index/`. Indexes are reused until the source-file contents, chunking configuration, Docling version, or embedding deployment changes. The first indexing run may take longer while Docling downloads its tokenizer/document-processing models and Azure computes embeddings.

At query time, semantic FAISS results are combined with BM25 keyword results. Retrieved excerpts retain source and page/chunk locators for the report citations. The local cache is disposable and can be removed to force a rebuild.

## Web App (Streamlit)

```powershell
python -m pip install -e ".[deep,app]"
streamlit run src/agentic_piping/app.py
```

Pick or upload a case in the sidebar, set follow-up rounds, steering, factor approval and reasoning effort, and press **Run roundtable**. The trace streams in as the agents work. When the director pauses (`Human steering`), choose **Continue**, **Stop and synthesise**, or type steering text. The result page shows the synthesis, the Hc/L distribution, lessons learned and the 600-character specialist answers, with JSON and HTML timeline downloads.

Under **Type in case**, the *Figures and files* panel accepts PNG/JPG figures, PDF reports and CSV/Excel tables of a particle size distribution. Pick the section, press **Read values from file**, review the extracted d10/d15/d50/d60/d70/d85, fines (<63 µm) and Cu, then **Add to case**. The rows enter the case table with source `figure:<file>` (so `soil.d70` and `soil.fines_content` feed the Sellmeijer calculation and lab matching, and conflicts with typed values are flagged). Images and PDFs are read by the chat deployment, which must accept image input (override with `AZURE_OPENAI_VISION_DEPLOYMENT`); tables are parsed without a model. The specialists also get a `view_attachment` tool to inspect the original figure. Values read from a curve are approximate, so check them. In case JSON files, an optional `attachments` list (`section_id`, `path`, optional `kind`, `filename`, `summary`) does the same.

Deployment: `docker build -t piping-roundtable .` then run with the Azure variables from `.env.example` as environment variables and port 8501 published. The image bakes in `data/` and the prebuilt `.cache/evidence-index` (build the indexes locally first; the app never builds them). Set `APP_PASSWORD` to require a password. Runs are in-memory per browser session and one run at a time per session, so put the app behind your organisation's authentication/network controls before sharing it; the sources and case data are sent to your Azure OpenAI deployment only.

## Deep Agents Engine

`--engine deep` runs the roundtable on the [LangChain Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview) harness instead of the fixed pipeline. The director is the main agent: it plans, delegates opening analyses to the Experimental, Physics and Modelling subagents in parallel, decides which follow-up questions to ask (at most `ROUNDTABLE_TURNS`), writes the synthesis, and submits correction factors. Deterministic code stays in plain Python and is exposed as tools: `get_case` (Sellmeijer baseline), `search_literature` (per-specialist FAISS+BM25 index), `match_lab_tests`, `propose_correction_factors` (validates ranges and returns errors for retry) and `compute_distribution` (Monte Carlo). The director also has `make_chart`: it writes matplotlib code to explain the discussion and result (distribution vs Sellmeijer, factor ranges, how opinions moved). The code is checked against an allow-list (no imports, file or OS access) and run in a separate isolated process with a 30 s timeout and no credentials in its environment; this limits model-written code but is not a hard security boundary. Charts (max 6) are stored as base64 PNG under `charts` in the report and shown in the web app and `output.html`. The rest of the report schema is unchanged. `legacy` remains the default and makes no charts.

```powershell
python -m pip install -e ".[deep]"
agentic-piping roundtable .\case.json --engine deep
agentic-piping roundtable .\case.json --engine deep --approve-factors   # confirm before the distribution is computed
agentic-piping roundtable .\case.json --engine deep --thread-id run1 --resume   # continue an interrupted run
agentic-piping roundtable .\case.json --engine deep --steer   # human in the loop
```

Specialist replies are limited to 600 characters (the middleware asks once for a rewrite, then truncates); agents may reason freely before answering. Set `AZURE_OPENAI_REASONING_EFFORT` (`low`/`medium`/`high`) in `.env` to raise reasoning on reasoning-capable deployments. With `--steer`, the director pauses after the opening round and after each follow-up round with a ≤600-character summary and its proposed next question. Reply `continue`, `stop` (go to synthesis), or free text that steers the next question; steering is recorded in the trace.

Checkpoints are stored in `.cache/deep-checkpoints.sqlite`. Because the director chooses the flow, runs are less repeatable than `legacy`; call count is bounded by the prompt and a recursion limit. Tests (no network): `python -m pip install -e ".[deep,test]"; pytest tests`.

## Objective and Output

The roundtable targets a distribution of the **critical gradient Hc/L for piping progression** (not initiation). Sellmeijer [3] gives the baseline; the director elicits per-aspect correction-factor ranges (P5/P50/P95) for aspects Sellmeijer ignores — fines, grading (erosion resistance, not scale-dependent) and exit type, anisotropy, layering (geohydrology, possibly scale-dependent) — and `distribution.py` combines them (independent lognormal factors, fixed-seed Monte Carlo) into `distributions` in the report, with `lessons_learned`. Case inputs may instead give `soil.hydraulic_conductivity_horizontal` in m/s; intrinsic permeability is then derived with μ = 1.33e-3 Pa·s. Optional context fields: `soil.fines_content` (%), `soil.anisotropy_kh_kv`, `geometry.exit_type`, `geology.layering`.

## Sellmeijer Equation [3]

The calculator implements the base two-force rule [3] from [05_Sellmeijer.pdf](data/Modelling%20agent/05_Sellmeijer.pdf), not the paper's later empirical adaptation [6]. It reports the factor breakdown and critical head per section. The geometry factor assumes a constant-thickness sand layer.

$$
\frac{H_c}{L}=F_R F_S F_G,\qquad
F_R=\eta\frac{\gamma'_p}{\gamma_w}\tan\theta,\qquad
F_S=\frac{d_{70}}{\sqrt[3]{\kappa L}},\qquad
F_G=0.91\left(\frac{D}{L}\right)^{\frac{0.28}{(D/L)^{2.8}-1}+0.04}
$$

Here $D$ is sand-layer thickness, $L$ seepage length, $d_{70}$ the particle diameter, and $\kappa$ intrinsic permeability. The implementation evaluates the continuous limit of $F_G$ at $D/L=1$.

The printed equation uses a dimensionless resistance coefficient `η`; the nomenclature separately lists White's constant `K`. The calculator does not assume these are interchangeable or assign a default. Supply `model.resistance_coefficient_eta` with its source. All required values must be source-backed. Missing, conflicting, unsupported-unit, or physically invalid inputs prevent calculation for that section; supported unit conversions are explicit in the adapter.

The report includes independent specialist analyses and retrieved source excerpts with page/table citations, alongside per-section calculation status. It does not produce failure probabilities. Review results as decision support, not as a design certification.



Modelling is deterministic but mayeb we should do it in another way
The output si governed by the director , verding met critique  vervallen over wat meer varchnelijk is 
input absolute parameters doesnt give room for interpretation.... 
Aspect that are not in the model (geological features)
Critical gradient (output) instead of critical head
lessons learned