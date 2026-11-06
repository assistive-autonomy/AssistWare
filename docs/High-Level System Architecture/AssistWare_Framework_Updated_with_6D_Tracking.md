# AssistWare : An Experimental Platform and Digital Twin for Assistive Kitchen Autonomy


- **Demo 1 — Robotic Manipulation:** A simple tea-preparation task.
- **Demo 2 — Agent Tracking and Monitoring:** A live dashboard for tracking and logging the world state, including the 6D poses of all relevant agents within the kitchen environment.


## 1. High-Level (initial) System Architecture

```mermaid
%%{init: {"theme":"base","themeVariables":{"background":"#FFFFFF","fontFamily":"Inter, Segoe UI, Arial, sans-serif","fontSize":"15px","primaryTextColor":"#18354C","lineColor":"#8198AB"},"flowchart":{"htmlLabels":true,"curve":"basis","nodeSpacing":40,"rankSpacing":48}}}%%
flowchart TB
    ENV["<b>Kitchen Environment</b><br/>(human, objects, robot)"]
    SENSE["<b>Multi-Modal Sensing</b><br/>(RealSense / RGB-D)"]
    SCENE["<b>Perception &amp; Scene Understanding</b><br/>• Object detection<br/>• 6D pose estimation<br/>• Multi-object tracking<br/>• Human/activity tracking"]
    TWIN["<b>Digital Twin / World State</b><br/>in Isaac Sim<br/>• Live scene replica<br/>• Object states<br/>• Human-related states"]
    ROBOT["<b>Robot Assistance Branch</b><br/><i>“Prepare tea for me”</i><br/>robot manipulation"]
    MONITOR["<b>Monitoring Branch</b><br/><i>“Monitor user activities”</i><br/>• Activity recognition<br/>• Object usage tracking<br/>• Event logging<br/>• Dashboard / analytics"]

    ENV --> SENSE --> SCENE --> TWIN
    TWIN --> ROBOT
    TWIN --> MONITOR

    class ENV,SENSE,SCENE foundation
    class TWIN digitalTwin
    class ROBOT assistance
    class MONITOR foundation

    classDef foundation fill:#F2F6FA,stroke:#8299AC,stroke-width:1.8px,color:#18354C,rx:12px,ry:12px;
    classDef digitalTwin fill:#E9F2FA,stroke:#527FA2,stroke-width:1.8px,color:#18354C,rx:12px,ry:12px;
    classDef assistance fill:#E7F1FA,stroke:#357CA8,stroke-width:1.8px,color:#18354C,rx:12px,ry:12px;
    classDef robot fill:#EAF5F3,stroke:#4E978D,stroke-width:1.8px,color:#18354C,rx:12px,ry:12px;

    linkStyle default stroke:#8198AB,stroke-width:1.8px;
```

## 2. Robot Assistance Branch : Four Manipulation Paths

```mermaid
%%{init: {"theme":"base","themeVariables":{"background":"#FFFFFF","fontFamily":"Inter, Segoe UI, Arial, sans-serif","fontSize":"15px","primaryTextColor":"#18354C","lineColor":"#8198AB"},"flowchart":{"htmlLabels":true,"curve":"basis","nodeSpacing":40,"rankSpacing":48}}}%%
flowchart TB
    TASK["<b>Robot Assistance</b><br/><i>Task: “Prepare tea for me”</i>"]

    P1["<b>PATH 1 — CURRENT</b><br/><b>Pose-Based Manipulation</b><br/>6D pose → Grasp planning<br/>→ IK → Cartesian impedance<br/><i>Geometry-based and explainable</i>"]
    P2["<b>PATH 2</b><br/><b>Image-Based Visual Servoing</b><br/>RGB-D → Visual features<br/>→ Visual error → Robot motion<br/><i>Reactive, without full 6D object pose</i>"]
    P3["<b>PATH 3</b><br/><b>Learned Visuomotor Policy</b><br/>RGB-D + Robot state<br/>→ Diffusion Policy / ACT → Actions<br/><i>Learns manipulation from demonstrations</i>"]
    P4["<b>PATH 4</b><br/><b>VLA + Force Feedback</b><br/>Vision + Language + Force<br/>→ Learned actions<br/><i>Instruction-driven, contact-aware manipulation</i>"]

    FR3["<b>Franka FR3 Robot</b><br/>Real robot / Isaac Sim"]

    TASK --> P1 & P2 & P3 & P4
    P1 & P2 & P3 & P4 --> FR3

    class TASK,P2,P3,P4 foundation
    class P1 assistance
    class FR3 robot

    classDef foundation fill:#F2F6FA,stroke:#8299AC,stroke-width:1.8px,color:#18354C,rx:12px,ry:12px;
    classDef digitalTwin fill:#E9F2FA,stroke:#527FA2,stroke-width:1.8px,color:#18354C,rx:12px,ry:12px;
    classDef assistance fill:#E7F1FA,stroke:#357CA8,stroke-width:1.8px,color:#18354C,rx:12px,ry:12px;
    classDef robot fill:#EAF5F3,stroke:#4E978D,stroke-width:1.8px,color:#18354C,rx:12px,ry:12px;

    linkStyle default stroke:#8198AB,stroke-width:1.8px;
```

### Four interchangeable approaches

| Path | Strategy | Principal input | Output / control concept | Role in AssistWare |
|---|---|---|---|---|
| **1 — Current** | Pose-based manipulation | Estimated 6D object pose and robot state | Grasp target → IK/motion planning → Cartesian impedance | First baseline for tea preparation |
| **2** | Image-based visual servoing (IBVS) | Visual features, optionally depth and robot state | Closed-loop visual error correction | Reactive manipulation without requiring a complete 6D object pose |
| **3** | Learned visuomotor policy (Diffusion Policy / ACT) | Camera observations and robot state | Learned robot action sequences | Learning movements from demonstrations |
| **4** | VLA + force feedback | Vision, language, robot state, and force feedback | Instruction-conditioned, contact-aware actions | Longer-term multimodal manipulation research |



### Visual workflow illustration

<!-- All image paths are relative to this Markdown file in the 'new' directory. -->
<table>
  <tr>
    <td align="center" valign="top">
      <b>Physical Tea Infuser</b><br/>
      <img src="./1.jpeg" width="220" alt="Physical tea infuser on the kitchen counter"/>
    </td>
    <td align="center" valign="middle" style="font-size: 34px; color: #8198AB; padding: 0 12px;">
      →
    </td>
    <td align="center" valign="top">
      <b>Digital Object</b><br/>
      <img src="./2.png" width="220" alt="Reconstructed three-dimensional tea infuser"/>
    </td>
    <td align="center" valign="middle" style="font-size: 34px; color: #8198AB; padding: 0 12px;">
      →
    </td>
    <td align="center" valign="top">
      <b></b><br/>
      <table>
        <tr>
          <td align="center">
            <b>Real-World Experimental Setup</b><br/>
            <img src="./real_environment.jpeg" width="260" alt="Real-world kitchen island with Franka robot and objects"/>
          </td>
        </tr>
        <tr>
          <td align="center" style="font-size: 28px; color: #8198AB; padding: 6px 0;">
            ↕
          </td>
        </tr>
        <tr>
          <td align="center">
            <b>Digital Twin Environment</b><br/>
            <img src="./digital_twin_env.png" width="260" alt="Isaac Sim digital twin of the kitchen"/>
          </td>
        </tr>
      </table>
    </td>
  </tr>
  <tr>
    <td colspan="5" align="center" style="padding-top: 20px;">
      <b>Example, 10 Hz (Live) 6D Object Pose Estimation and Tracking</b>
      <table>
        <tr>
          <td align="center" valign="top">
            <b>Isaac Sim Scene</b><br/>
            <img src="./example.png" width="370" alt="Isaac Sim scene with mug, tea infuser, and plate"/>
          </td>
          <td align="center" valign="middle" style="font-size: 34px; color: #8198AB; padding: 0 14px;">
            →
          </td>
          <td align="center" valign="top">
            <b>F2G-Pose — Live 6D Tracking</b><br/>
            <img src="./6dPose_Tracking.png" width="370" alt="F2G-Pose dashboard showing 6D object tracking overlays"/>
          </td>
        </tr>
      </table>
    </td>
  </tr>
</table>
