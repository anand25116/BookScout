create or replace table silver_books as
with enriched as (
    select
        cast(book_id as integer) as book_id,
        authors                  as enriched_authors,
        description              as raw_description
    from bronze_books_enriched
)
select
    b.book_id,
    b.goodreads_book_id,
    b.work_id,
    b.title,
    b.authors,
    cast(b.original_publication_year as integer)               as year,
    b.language_code,
    b.average_rating,
    b.ratings_count,
    b.image_url,
    coalesce(g.genres, []::varchar[])                          as genres,
    case
        when e.raw_description is null then 'missing'
        when not authors_agree(b.authors, e.enriched_authors) then 'author_mismatch'
        else 'ok'
    end                                                        as description_status,
    case when description_status = 'ok'
         then clean_description(e.raw_description) end         as description
from bronze_books b
left join enriched e using (book_id)
left join silver_book_genres g using (book_id);
