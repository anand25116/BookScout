-- One row per (user, book). goodbooks ids are contiguous: books 1-10000, users 1-53424.
create or replace table silver_ratings as
select
    cast(user_id as integer) as user_id,
    cast(book_id as integer) as book_id,
    cast(rating as tinyint)  as rating
from bronze_ratings
where rating between 1 and 5
qualify row_number() over (partition by user_id, book_id order by rating desc) = 1;
