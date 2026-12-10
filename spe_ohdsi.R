# OHDSI helpers for the Secure Processing Environment.
#
# Sourced at the start of every R session in the SPE (see Dockerfile.spe.ohdsi).
# They point the standard OHDSI packages at the permit's CDM-shaped views:
#
#   CDM_SCHEMA      read-only OMOP CDM views limited to what the permit covers
#   RESULTS_SCHEMA  the one schema the permit's user may write to (cohort tables)
#
#   conn   <- spe_connect()
#   cohort <- spe_generate_cohort("/home/jovyan/cohort.json", cohort_id = 1, name = "My cohort")
#   spe_cohort_counts()
#
# Cohort definitions are the JSON that ATLAS exports (Circe expressions). Counts are
# aggregates, but they still leave the SPE only through the output airlock.

spe_cdm_schema <- function() Sys.getenv("CDM_SCHEMA")
spe_results_schema <- function() Sys.getenv("RESULTS_SCHEMA")
spe_cohort_table <- function() "cohort"

.spe_require <- function() {
  if (spe_cdm_schema() == "" || spe_results_schema() == "") {
    stop("CDM_SCHEMA / RESULTS_SCHEMA are not set. OHDSI tools need a pseudonymized permit.")
  }
}

# Connection details for DatabaseConnector, taken from the DATABASE_URL the SPE was
# started with (postgresql://user:password@host:port/database).
spe_connection_details <- function() {
  url <- Sys.getenv("DATABASE_URL")
  m <- regmatches(url, regexec("^postgresql://([^:]+):([^@]*)@([^:/]+):?([0-9]*)/(.+)$", url))[[1]]
  if (length(m) != 6) stop("DATABASE_URL is not set or not a postgresql:// URL")
  DatabaseConnector::createConnectionDetails(
    dbms = "postgresql",
    server = paste0(m[4], "/", m[6]),
    port = if (m[5] == "") 5432 else as.integer(m[5]),
    user = utils::URLdecode(m[2]),
    password = utils::URLdecode(m[3]),
    pathToDriver = Sys.getenv("DATABASECONNECTOR_JAR_FOLDER", "/opt/jdbc")
  )
}

spe_connect <- function() DatabaseConnector::connect(spe_connection_details())

# Generate one cohort from a Circe (ATLAS) cohort definition.
#   definition  path to a .json file, or the JSON itself as a string
# Returns a data frame with the cohort id, name, entries and distinct persons.
spe_generate_cohort <- function(definition, cohort_id = 1, name = "cohort") {
  .spe_require()
  json <- if (file.exists(definition)) paste(readLines(definition, warn = FALSE), collapse = "\n") else definition
  expression <- CirceR::cohortExpressionFromJson(json)
  sql <- CirceR::buildCohortQuery(expression, CirceR::createGenerateOptions(generateStats = FALSE))
  cohort_set <- data.frame(
    cohortId = cohort_id, cohortName = name, sql = sql, json = json,
    stringsAsFactors = FALSE
  )
  table_names <- CohortGenerator::getCohortTableNames(cohortTable = spe_cohort_table())
  details <- spe_connection_details()
  CohortGenerator::createCohortTables(
    connectionDetails = details,
    cohortDatabaseSchema = spe_results_schema(),
    cohortTableNames = table_names,
    incremental = TRUE
  )
  CohortGenerator::generateCohortSet(
    connectionDetails = details,
    cdmDatabaseSchema = spe_cdm_schema(),
    cohortDatabaseSchema = spe_results_schema(),
    cohortTableNames = table_names,
    cohortDefinitionSet = cohort_set
  )
  counts <- spe_cohort_counts()
  counts[counts$cohort_id == cohort_id, , drop = FALSE]
}

# Entries and distinct persons per generated cohort.
spe_cohort_counts <- function() {
  .spe_require()
  conn <- spe_connect()
  on.exit(DatabaseConnector::disconnect(conn))
  sql <- paste0(
    "SELECT cohort_definition_id AS cohort_id, COUNT(*) AS entries, ",
    "COUNT(DISTINCT subject_id) AS persons FROM ", spe_results_schema(), ".", spe_cohort_table(),
    " GROUP BY cohort_definition_id ORDER BY cohort_definition_id"
  )
  counts <- DatabaseConnector::querySql(conn, sql)
  names(counts) <- tolower(names(counts))
  counts
}
