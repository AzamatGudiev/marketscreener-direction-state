"""Generate descriptive JSON Schemas and draft handoff templates."""

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]


def save(relative, value):
    path=ROOT/relative
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def main():
    number={"type":"number"}
    timestamp={"type":"integer","minimum":0,"multipleOf":60000}
    nullable_timestamp={"anyOf":[timestamp,{"type":"null"}]}
    row={"type":"array","minItems":6,"maxItems":6,"items":number}
    item={"type":"object","additionalProperties":False,
          "required":["symbol","state","reason","pointsCount","windowStartTimestamp","windowEndTimestamp","timestamps","features"],
          "properties":{
              "symbol":{"type":"string","minLength":1},"state":{"enum":["READY","WARMUP","STALE","INVALID"]},
              "reason":{"type":"string"},"pointsCount":{"type":"integer","minimum":0,"maximum":64},
              "windowStartTimestamp":{"anyOf":[timestamp,{"type":"null"}]},
              "windowEndTimestamp":{"anyOf":[timestamp,{"type":"null"}]},
              "timestamps":{"type":"array","maxItems":64,"uniqueItems":True,"items":timestamp},
              "features":{"type":"array","maxItems":64,"items":row}},
          "allOf":[{"if":{"properties":{"state":{"const":"READY"}}},
                     "then":{"properties":{"pointsCount":{"const":64},"timestamps":{"minItems":64},"features":{"minItems":64}}},
                     "else":{"properties":{"reason":{"minLength":1}}}}]}
    columns=["rd_value","open","high","low","close","volume"]
    save("schemas/input.schema.json",{
        "$schema":"https://json-schema.org/draft/2020-12/schema","title":"MarketScreener internal 1m input v1",
        "description":"Internal test contract. Real API mapping is pending. Reference semantic checks are in contracts.py.",
        "type":"object","additionalProperties":False,
        "required":["schema_version","timeframe","lookbackSteps","featureColumns","generatedAt","items"],
        "properties":{"schema_version":{"const":"1.0.0"},"timeframe":{"const":"1m"},"lookbackSteps":{"const":64},
                      "featureColumns":{"const":columns},"generatedAt":{"type":"string","format":"date-time"},
                      "items":{"type":"array","minItems":1,"items":item}}})
    props={
        "schema_version":{"const":"1.0.0"},"symbol":{"type":"string","minLength":1},"timeframe":{"const":"1m"},
        "window_end_timestamp":nullable_timestamp,"as_of_timestamp":nullable_timestamp,"generated_at":{"type":"string","format":"date-time"},
        "model_version":{"type":"string","minLength":1},"feature_schema_version":{"type":"string","minLength":1},
        "label_definition_version":{"type":"string","minLength":1},"processing_id":{"type":"string","minLength":1},
        "status":{"enum":["OK","WARMUP","STALE","INVALID","MODEL_UNAVAILABLE","ERROR"]},
        "prediction":{"type":["integer","null"],"enum":[-1,0,1,None]},
        "class_name":{"enum":["SELL_HOLD","NEUTRAL","BUY_HOLD",None]},
        "probabilities":{"anyOf":[{"type":"array","minItems":3,"maxItems":3,"items":{"type":"number","minimum":0,"maximum":1}},{"type":"null"}]},
        "confidence":{"type":["number","null"],"minimum":0,"maximum":1},"reason":{"type":"string"}}
    save("schemas/prediction.schema.json",{
        "$schema":"https://json-schema.org/draft/2020-12/schema","title":"MarketScreener internal prediction v1",
        "type":"object","additionalProperties":False,"required":list(props),"properties":props,
        "allOf":[{"if":{"properties":{"status":{"const":"OK"}}},
                   "then":{"properties":{"window_end_timestamp":timestamp,"as_of_timestamp":timestamp,"prediction":{"type":"integer"},"class_name":{"type":"string"},"probabilities":{"type":"array"},"confidence":{"type":"number"}}},
                   "else":{"properties":{"prediction":{"type":"null"},"class_name":{"type":"null"},"probabilities":{"type":"null"},"confidence":{"type":"null"},"reason":{"minLength":1}}}}]})
    save("templates/feature-schema.template.json",{
        "status":"draft","version":"direction-features-v1","lookback_steps":64,"input_columns":columns,
        "features":[],"normalization":{"method":None,"fit_on":"train_only","stored_with_model":True},
        "available_information":"closed_input_window_only","owner":"participant_3"})
    save("templates/label-definition.template.json",{
        "status":"draft","version":"direction-labels-v1","method":"fixed_horizon_return_and_persistence",
        "horizon_bars":10,"deadband":{"method":None,"parameters":None},
        "persistence":{"method":"fraction_of_future_closes_on_same_side","fraction":None},
        "future_data_allowed_for_labels_only":True,"parameter_selection_splits":["train","validation"],
        "label_available_timestamp":"close time of last candle used by the label generator",
        "exclude_incomplete_future":True,"exclude_gaps":True,"owner":"participant_2"})
    save("templates/model-card.template.json",{
        "status":"awaiting_trained_model","model_version":None,"algorithm":None,
        "dataset_manifest":"manifests/dataset-manifest.json","split_config":"configs/split.json",
        "feature_schema_version":None,"label_definition_version":None,"training_command":None,
        "seed":42,"validation_metrics":None,"final_test_metrics":None,
        "probabilities_calibrated":None,"limitations":[],"owner":"participant_3"})


if __name__=="__main__":
    main()
