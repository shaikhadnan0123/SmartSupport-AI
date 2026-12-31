# Databricks notebook source
# MAGIC %md
# MAGIC # SmartSupport AI — Databricks Free Edition Mirror (Bronze / Silver / Gold Delta + Unity Catalog + MLflow)
# MAGIC
# MAGIC **Honesty Framing:** Built for **Databricks Free Edition** to practice Medallion Delta Lake architecture,
# MAGIC Unity Catalog table governance, and MLflow experiment tracking/registry without spinning up paid Azure Databricks clusters.
# MAGIC Upload `aa_dataset-tickets-multi-lang-5-2-50-version.csv` to a Unity Catalog Volume first.

# COMMAND ----------

from pyspark.sql import functions as F
import mlflow
from mlflow.models import infer_signature
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import GroupShuffleSplit

CATALOG = "workspace"
SCHEMA = "smartsupport_ai"
RAW_CSV_VOLUME_PATH = "/Volumes/workspace/smartsupport_ai/raw/aa_dataset-tickets-multi-lang-5-2-50-version.csv"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")

# COMMAND ----------
# MAGIC %md
# MAGIC ## 1. Bronze Layer — Raw Ingestion with Provenance Metadata

# COMMAND ----------

bronze_df = (
    spark.read.option("header", True)
    .option("multiLine", True)
    .option("escape", '"')
    .csv(RAW_CSV_VOLUME_PATH)
    .withColumn("ingested_at_utc", F.current_timestamp())
    .withColumn("source_file", F.lit("aa_dataset-tickets-multi-lang-5-2-50-version.csv"))
)

bronze_df.write.format("delta").mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.tickets_bronze")

# COMMAND ----------
# MAGIC %md
# MAGIC ## 2. Silver Layer — English Slice, HTML Cleaning, Leakage Exclusion (`answer` dropped)

# COMMAND ----------

silver_df = (
    spark.table(f"{CATALOG}.{SCHEMA}.tickets_bronze")
    .filter(F.lower(F.col("language")) == "en")
    .filter(F.col("body").isNotNull() & F.col("queue").isNotNull() & F.col("priority").isNotNull())
    .withColumn("subject_clean", F.coalesce(F.regexp_replace(F.col("subject"), "<br\\s*/?>", " "), F.lit("")))
    .withColumn("body_clean", F.regexp_replace(F.col("body"), "<br\\s*/?>", " "))
    .withColumn(
        "text",
        F.concat_ws("\n", F.concat(F.lit("Subject: "), F.col("subject_clean")), F.concat(F.lit("Body: "), F.col("body_clean")))
    )
    .drop("answer", "version", "tag_1", "tag_2", "tag_3", "tag_4", "tag_5", "tag_6", "tag_7", "tag_8")
)

silver_df.write.format("delta").mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.tickets_silver")

# COMMAND ----------
# MAGIC %md
# MAGIC ## 3. Gold Layer — Feature Summary & Queue/Priority Aggregations

# COMMAND ----------

gold_summary_df = (
    spark.table(f"{CATALOG}.{SCHEMA}.tickets_silver")
    .groupBy("queue", "priority")
    .agg(
        F.count("*").alias("ticket_count"),
        F.avg(F.size(F.split(F.col("text"), r"\s+"))).alias("avg_word_count"),
    )
)

gold_summary_df.write.format("delta").mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.ticket_queue_priority_gold")

# COMMAND ----------
# MAGIC %md
# MAGIC ## 4. MLflow Training Run & Unity Catalog Model Registration

# COMMAND ----------

pdf = spark.table(f"{CATALOG}.{SCHEMA}.tickets_silver").select("text", "queue", "priority").toPandas()
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, val_idx = next(splitter.split(pdf, pdf["queue"], groups=pdf["text"]))
train_pdf, val_pdf = pdf.iloc[train_idx], pdf.iloc[val_idx]

mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(f"/Shared/smartsupport-queue-mirror")

with mlflow.start_run(run_name="databricks_free_tfidf_logreg"):
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=40000, sublinear_tf=True)),
        ("clf", LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced")),
    ])
    pipe.fit(train_pdf["text"], train_pdf["queue"])
    preds = pipe.predict(val_pdf["text"])
    macro_f1 = f1_score(val_pdf["queue"], preds, average="macro")
    acc = accuracy_score(val_pdf["queue"], preds)
    mlflow.log_params({"model": "tfidf_logreg", "catalog": CATALOG, "schema": SCHEMA})
    mlflow.log_metrics({"val_macro_f1": macro_f1, "val_accuracy": acc})
    sig = infer_signature(train_pdf["text"].head(3).tolist(), pipe.predict(train_pdf["text"].head(3).tolist()))
    mlflow.sklearn.log_model(
        pipe,
        artifact_path="model",
        signature=sig,
        registered_model_name=f"{CATALOG}.{SCHEMA}.queue_classifier",
    )
    print(f"Databricks Free Edition Mirror Run Complete -> macro_f1={macro_f1:.4f}, acc={acc:.4f}")
