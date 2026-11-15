# Kitchen Assistive Autonomy

**Subject:** Redesign of the kitchen assistive-autonomy system around **CookED** (research/development) and **AssistWare** (engineering/integration/product-oriented platform).  

## 1. Ram (whiteboard) diagram

```mermaid
flowchart TB
    S["Sensors"] --> P["Proc"] --> V["'Views'"]

    subgraph AW["Rel. (AW) release side"]
        direction LR
        PP["Pick & place"]
        UNL["..."]
    end

    subgraph CD["Dev. (CookED) development side"]
        direction LR
        VERT["Assistax"]
        RS["Robot skills"]
        INT["Inter. skills<br/>Assistance"]
        RS --- INT
    end

    V --> PP
    V --> UNL

    RS -.-> VISION["Smart home style<br/>domestic robots<br/>for assistance"]
    INT -.-> VISION

    VERT -.-> NEW["New robot sys"]
    VISION --> FIELD["Field expts<br/>w/ stakeholders"]
    VISION -.-> IP["IP for 'product'"]

    COOKNOTE["CookED<br/>(Packages & cap.?)"] -.-> NEW
    AWNOTE["AssistWare<br/>Middleware & integ. (ROS)"] -.-> IP

    classDef source fill:#f0f4f8,stroke:#6f879b,color:#18354c;
    classDef research fill:#fff7e8,stroke:#bd8b46,color:#402f1a;
    classDef engineering fill:#e9f4ff,stroke:#4d87b5,color:#18354c;
    classDef uncertain fill:#f7f7f7,stroke:#999,color:#555,stroke-dasharray:4 3;
    class S,P,V source;
    class RS,INT,NEW,COOKNOTE research;
    class PP,FIELD,AWNOTE engineering;
    class UNL,VERT,IP uncertain;
```

**How closely this matches the sketch:** The sensor-processing-views sequence, the `Rel. (AW)` / `Dev. (CookED)` division, `Pick & place`, two overlapping skills circles, the domestic-assistance statement, field experiments, and the product/IP notes are all visible. The diagram uses dashed arrows where the original shows circles, proximity, or unclear connections instead of a clean flow arrow. The two circles labelled **Robot skills** and **Inter. skills / Assistance** overlap in the source; a line between them above is only a representational substitute for that overlap.

## 2. Approach expressed by the sketch

### A. Distinguish a release-oriented stream from a development-oriented stream

The approach separates **research and experimentation (CookED)** from the **engineering and delivery of a usable robotics system (AssistWare)**.

| CookED | AssistWare |
|---|---|
| Research-oriented **development** | Engineering-oriented **release/integration** |
| Investigate new robotic systems and skills | Assemble, package, and integrate capabilities for a usable system |
| Feed experimental work into evaluations and demonstrations | Provide a platform for assistive applications and possible product direction |

### B. Shared foundation and suggested responsibilities

Ram draws **Sensors → Processing → Views** above the CookED/AssistWare division, suggesting a shared foundation.

| Responsibility | Suggested owner |
|---|---|
| Research approaches and algorithms | CookED |
| Evaluating sensors and hardware options | CookED |
| Physical sensor setup, calibration, and ROS 2 infrastructure | AssistWare |
| Integration, reliability, and deployment | AssistWare |
| Overall system architecture and major hardware decisions | Joint decision / System architect |

### C. Questions to clarify with Ram

1. **Where do stakeholder user stories enter the new workflow?** Are they managed in a shared Kitchen Assistive Autonomy backlog and distributed between CookED and AssistWare, or does each project maintain its own backlog?
2. **Who owns planning and task breakdown?** Which project turns user stories into epics, issues, and tasks and assigns the required capabilities?
3. **How is CookED's research agenda defined?** Does CookED independently define research objectives, primarily develop capabilities requested by AssistWare, or do both approaches coexist?

### D. Possible workflows

| # | Possible workflow | Interpretation |
|---|---|---|
| 1 | Stakeholder → AssistWare → CookED | AssistWare receives user stories and asks CookED to develop missing capabilities. |
| 2 | Stakeholder → CookED → AssistWare | CookED develops and demonstrates solutions; AssistWare turns successful results into usable software. |
| 3 | Stakeholder → Shared backlog → Both | User stories belong to the overall Kitchen Assistive Autonomy project. Work is divided between CookED and AssistWare. |
| 4 | Two independent pipelines | CookED has research objectives; AssistWare has product user stories. They exchange capabilities when needed. |
| 5 | Capabilities first → Applications later | CookED develops robot skills; AssistWare packages them. Stakeholder applications are built from available skills. |

### E. Example of a more standard R&D workflow (proposed)

1. **Stakeholder:** Requests a user story, e.g. “Prepare tea for me.”
2. **AssistWare:** Creates epics and issues and identifies the required capabilities.
3. **CookED:** Researches and develops missing or experimental capabilities.
4. **AssistWare:** Integrates validated capabilities into the system and delivers the application.
