# Classroom phone dataset placeholder

Place consented and labeled classroom imagery here using YOLO format:

```text
classroom-phones/
├── images/{train,val,test}/
├── labels/{train,val,test}/
└── data.yaml
```

For a phone-only detector, use class index `0` for `cell phone`. Capture multiple viewpoints and phone scales (near/middle/far), desk and hand-held phones, partial occlusion, lighting changes, and hard negatives. Reserve a separate labeled test split. Do not commit classroom images unless all relevant permissions allow it.
