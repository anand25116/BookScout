-- The exact text every content model sees. text_hash drives incremental re-embedding.
create or replace table gold_book_text as
select
    book_id,
    title || ' by ' || authors
        || case when len(genres) > 0 then '. Genres: ' || array_to_string(genres, ', ') else '' end
        || case when description is not null then '. ' || description else '' end as text
from silver_books;

alter table gold_book_text add column text_hash varchar;
update gold_book_text set text_hash = text_hash(text);
