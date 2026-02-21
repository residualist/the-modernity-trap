#!/usr/bin/env Rscript
# fetch_wic_data.R
#
# This script fetches two datasets from the Wittgenstein Centre (WIC) using the wcde package:
# 1. Education Population data (epop) - for calculating female education percentage
# 2. Total Fertility Rate (tfr) data
#
# Both datasets use Scenario 2 (SSP2 Medium)

# Load required library
library(wcde)

# Create results directory if it doesn't exist
if (!dir.exists("../../results")) {
  dir.create("../../results", recursive = TRUE)
}

# ============================================================================
# Dataset A: Education Population (epop)
# ============================================================================
cat(paste(rep("=", 60), collapse=""), "\n")
cat("Fetching Education Population Data (epop)\n")
cat(paste(rep("=", 60), collapse=""), "\n")

# Fetch education population data
# Indicator: "epop" (Population by education status)
# Scenario: 2 (SSP2 Medium)
# Get all age groups and both sexes, then filter for specific groups
wic_education <- get_wcde(
  indicator = "epop",
  scenario = 2,
  pop_age = "all",
  pop_sex = "both",
  pop_edu = "six"  # Use "six" for detailed education categories
)

# Filter for Female sex and specific age groups (20-39)
# Age groups: 20--24, 25--29, 30--34, 35--39
target_ages <- c("20--24", "25--29", "30--34", "35--39")

# Check if required columns exist
if (!"sex" %in% colnames(wic_education)) {
  stop("ERROR: 'sex' column not found in education data. Available columns: ", 
       paste(colnames(wic_education), collapse = ", "))
}
if (!"age" %in% colnames(wic_education)) {
  stop("ERROR: 'age' column not found in education data. Available columns: ", 
       paste(colnames(wic_education), collapse = ", "))
}

# Filter for Female sex and target age groups
wic_education <- wic_education[
  wic_education$sex == "Female" & 
  wic_education$age %in% target_ages,
]

cat("Education data fetched and filtered successfully.\n")
cat("Shape:", nrow(wic_education), "rows ×", ncol(wic_education), "columns\n")
cat("Columns:", paste(colnames(wic_education), collapse = ", "), "\n")
cat("Unique age groups:", paste(unique(wic_education$age), collapse = ", "), "\n")
cat("Unique sexes:", paste(unique(wic_education$sex), collapse = ", "), "\n\n")

# Save to CSV
output_file_edu <- "../../results/wic_education_raw.csv"
write.csv(wic_education, file = output_file_edu, row.names = FALSE)
cat("Saved to:", output_file_edu, "\n\n")

# ============================================================================
# Dataset B: Total Fertility Rate (tfr)
# ============================================================================
cat(paste(rep("=", 60), collapse=""), "\n")
cat("Fetching Total Fertility Rate Data (tfr)\n")
cat(paste(rep("=", 60), collapse=""), "\n")

# Fetch TFR data
# Indicator: "tfr" (Total Fertility Rate)
# Scenario: 2 (SSP2 Medium)
wic_tfr <- get_wcde(
  indicator = "tfr",
  scenario = 2
)

cat("TFR data fetched successfully.\n")
cat("Shape:", nrow(wic_tfr), "rows ×", ncol(wic_tfr), "columns\n")
cat("Columns:", paste(colnames(wic_tfr), collapse = ", "), "\n\n")

# Save to CSV
output_file_tfr <- "../../results/wic_tfr_raw.csv"
write.csv(wic_tfr, file = output_file_tfr, row.names = FALSE)
cat("Saved to:", output_file_tfr, "\n\n")

cat(paste(rep("=", 60), collapse=""), "\n")
cat("All data fetched successfully!\n")
cat(paste(rep("=", 60), collapse=""), "\n")
