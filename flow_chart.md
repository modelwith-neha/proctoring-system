# Exam Cheating Detection System - Flow Chart

Below is a detailed flow chart describing the step-by-step logic and data flow of the proctoring system. Use this as a reference for understanding the system’s operation and for demo or documentation purposes.

---

```mermaid
flowchart TD
    A[Start: Launch Script] --> B[Initialize Webcam]
    B --> C{Webcam Feed OK?}
    C -- No --> Z1[Show Error, Wait for User to Quit]
    C -- Yes --> D[Pre-Calibration Timer]
    D --> E[Calibration Phase]
    E --> F{Face Detected?}
    F -- No --> Z2[Show Calibration Error, Wait for User to Quit]
    F -- Yes --> G[Set Calibration Baseline]
    G --> H[Main Monitoring Loop]
    H --> I[Capture Frame]
    I --> J[Run Object Detection (RT-DETR/YOLO)]
    J --> K[Run Face Mesh & Detection (MediaPipe)]
    K --> L[Analyze Mouth, Eyes, Head Pose, Multiple Faces]
    L --> M[Update Suspicious/Safe Stats]
    M --> N{Suspicious Activity Detected?}
    N -- Yes --> O[Show Warning Overlay]
    O --> P{Warnings >= 3?}
    P -- Yes --> Q[Show "High Probability of Cheating" Banner]
    Q --> R[Pause, Close Feed, Penalize Session]
    P -- No --> H
    N -- No --> H
    H --> S{User Action: 'q', 'ESC', Window Close?}
    S -- Yes --> T[Graceful Shutdown]
    S -- No --> H
    T --> U[Show Session Summary]
    R --> U
    Z1 --> U
    Z2 --> U
    U[End]
```

---
**Legend:**
- Rectangles: Process steps
- Diamonds: Decision points
- Parallelograms: User actions or outputs
- Arrows: Data/control flow

---
To view this flow chart visually, copy the Mermaid code above into a Mermaid live editor (https://mermaid.live/) or use a Markdown viewer that supports Mermaid diagrams.
