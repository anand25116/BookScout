-- Genres come from goodbooks' own shelf tags (not the extended file, whose rows can be shifted).
-- book_tags has a few duplicate (book, tag) rows and negative counts; both are cleaned here.
create or replace table silver_book_genres as
with tags as (
    select bt.goodreads_book_id, t.tag_name as genre, max(bt.count) as shelf_count
    from bronze_book_tags bt
    join bronze_tags t using (tag_id)
    join genre_vocab v on v.genre = t.tag_name
    where bt.count > 0
    group by 1, 2
),
ranked as (
    select *, row_number() over (partition by goodreads_book_id
                                 order by shelf_count desc, genre) as rnk
    from tags
)
select b.book_id, list(genre order by rnk) as genres
from ranked r
join bronze_books b using (goodreads_book_id)
where rnk <= 5
group by 1;
