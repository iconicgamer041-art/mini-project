# Phone verifier and detector fine-tuning data

Keep consented, permission-cleared images here. Do not commit identifiable classroom imagery. Use a group split: all frames from one camera recording/session and (where possible) each physical phone/calculator should remain in a single split. Never randomly split adjacent video frames; that leaks near-duplicates into validation/test.

## Suggested structure

```text
phone-verification/
  detector/                         # YOLO detection fine-tuning
    images/{train,val,test}/
    labels/{train,val,test}/        # normalized YOLO boxes; class 0 = cell phone
    data.yaml
  classifier/                       # verifier crops, manually labeled
    train/{mobile_phone,calculator,tv_remote,power_bank,small_tablet,wallet,other}/
    val/{...}/
    test/{...}/
    manifests/{train,val,test}.csv  # optional full-image boxes: image,x1,y1,x2,y2,label
  split-manifest.csv                # image path, class, session/group, split, consent reference
```

For the detector, phone objects receive class-0 boxes. Hard-negative images (calculator, remote, power bank, tablet, wallet, other rectangular/electronic objects) have empty YOLO label files. Keep phone examples diverse: held in hands (upright and sideways), on desks, front/back, sizes, near/middle/far scale, partial hand occlusion, glare, dark screens and varied light. Include negative classroom views as well as close object examples.

For the crop classifier, provide tight but contextual candidate crops with one primary labeled object. Add difficult phone examples (portrait, dark screen, partial hand cover) so orientation or occlusion alone does not become a rejection cue. Include hard negatives from real camera viewpoints and lookalike rectangles. Keep classes balanced enough to evaluate per-class errors; record source session/group and capture conditions in the manifest.

Use a group-aware split such as 70/15/15 by recording session/device group, then freeze test data before tuning. Review labels independently. Report per-class confusion counts plus phone precision/recall/F1. Do not treat pretrained CLIP similarity as calibrated probability or as evaluation accuracy.

For a full classroom frame with both a phone and calculator, put both manually labeled boxes in the manifest for that image. Coordinates are absolute pixels in the original frame; labels are `phone`, `calculator`, `remote`, `power_bank`, `tablet`, `wallet`, or `other`. The verifier test script matches YOLO phone candidates to these boxes and measures whether each candidate is accepted or rejected. The same image/session must not appear in another split.

The checked-in `data.example.yaml` is a template only. Replace `path` and add your collected files after consent and labeling. Existing COCO smoke images are not a calculator-vs-phone test set.
