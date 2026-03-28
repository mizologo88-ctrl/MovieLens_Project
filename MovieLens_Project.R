##########################################################
# MovieLens_Project.R
# Script R pour le projet MovieLens 10M
# Contient tout le code pour générer les prédictions et RMSE
##########################################################

# Installer et charger les packages
if(!require(tidyverse)) install.packages("tidyverse", repos = "http://cran.us.r-project.org")
if(!require(caret)) install.packages("caret", repos = "http://cran.us.r-project.org")
if(!require(tinytex)) install.packages("tinytex", repos = "http://cran.us.r-project.org")

library(tidyverse)
library(caret)
library(tinytex)

# Options
options(timeout = 120)

# Téléchargement et extraction du dataset MovieLens 10M
dl <- "ml-10M100K.zip"
if(!file.exists(dl))
  download.file("https://files.grouplens.org/datasets/movielens/ml-10m.zip", dl)

ratings_file <- "ml-10M100K/ratings.dat"
if(!file.exists(ratings_file)) unzip(dl, ratings_file)

movies_file <- "ml-10M100K/movies.dat"
if(!file.exists(movies_file)) unzip(dl, movies_file)

# Lecture et nettoyage des ratings
ratings <- as.data.frame(str_split(read_lines(ratings_file), fixed("::"), simplify = TRUE),
                         stringsAsFactors = FALSE)
colnames(ratings) <- c("userId", "movieId", "rating", "timestamp")
ratings <- ratings %>%
  mutate(userId = as.integer(userId),
         movieId = as.integer(movieId),
         rating = as.numeric(rating),
         timestamp = as.integer(timestamp))

# Lecture et nettoyage des movies
movies <- as.data.frame(str_split(read_lines(movies_file), fixed("::"), simplify = TRUE),
                        stringsAsFactors = FALSE)
colnames(movies) <- c("movieId", "title", "genres")
movies <- movies %>% mutate(movieId = as.integer(movieId))

# Fusion des datasets
movielens <- left_join(ratings, movies, by = "movieId")

# Création des ensembles edx et final_holdout_test
set.seed(1, sample.kind="Rounding")  # pour R 3.6+
test_index <- createDataPartition(y = movielens$rating, times = 1, p = 0.1, list = FALSE)
edx <- movielens[-test_index,]
temp <- movielens[test_index,]

final_holdout_test <- temp %>% 
  semi_join(edx, by = "movieId") %>% 
  semi_join(edx, by = "userId")

removed <- anti_join(temp, final_holdout_test)
edx <- rbind(edx, removed)

# Vérifications
cat("Dimensions de edx (lignes x colonnes) :\n")
print(dim(edx))

cat("\nDistribution des notes :\n")
print(table(edx$rating))

edx_genres <- edx %>% 
  separate_rows(genres, sep = "\\|") %>% 
  group_by(genres) %>% 
  summarise(n_ratings = n()) %>% 
  arrange(desc(n_ratings))

cat("\nNombre d'évaluations par genre :\n")
print(edx_genres)

# Modèle simple : moyenne globale
mu_hat <- mean(edx$rating)
predicted_ratings <- rep(mu_hat, nrow(final_holdout_test))

# Calcul du RMSE
rmse <- sqrt(mean((predicted_ratings - final_holdout_test$rating)^2))
cat("\nRMSE pour le modèle de moyenne globale : ", rmse, "\n")
