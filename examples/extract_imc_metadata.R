# Read metadata without loading or modifying the Seurat object through Seurat.
# Usage: Rscript examples/extract_imc_metadata.R input.rds output-directory
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2)
object <- readRDS(args[1])
metadata <- attr(object, "meta.data")
stopifnot(is.data.frame(metadata), !is.null(rownames(metadata)))
dir.create(args[2], recursive = TRUE, showWarnings = FALSE)
schema <- data.frame(
    column = names(metadata),
    class = vapply(metadata, function(x) paste(class(x), collapse = "/"), ""),
    missing = vapply(metadata, function(x) sum(is.na(x)), 0L),
    unique = vapply(metadata, function(x) length(unique(x)), 0L)
)
write.csv(schema, file.path(args[2], "metadata_schema.csv"), row.names = FALSE)
write.csv(data.frame(cell_id = rownames(metadata), metadata, check.names = FALSE),
          file.path(args[2], "cell_metadata.csv"), row.names = FALSE)
print(schema)
for (name in names(metadata)) {
    values <- unique(metadata[[name]])
    if (length(values) <= 40) {
        cat("\n", name, ":\n", sep = "")
        print(table(metadata[[name]], useNA = "ifany"))
    }
}
