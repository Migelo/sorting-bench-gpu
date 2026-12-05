program sort_bench_gpu
    use iso_fortran_env, only: int32, real32
    use omp_lib
    implicit none

    character(len=512) :: input_file, arg
    integer :: argc, repeats, warmup
    integer :: dim_id, npart, nx, ny, nz, rank_id, species_id
    integer,dimension(6) :: radix_bits_list
    integer :: rb
    integer, allocatable :: indx0(:), indy0(:), indz0(:)
    real(real32), allocatable :: px0(:), py0(:), pz0(:), pvx0(:), pvy0(:), pvz0(:), pq0(:)

    argc = command_argument_count()
    if (argc < 1) then
        print '(A)', 'Usage: sort_bench_gpu <sort_input.bin> [repeats] [warmup]'
        stop 1
    end if

    call get_command_argument(1, input_file)
    repeats = 20
    warmup = 2
    if (argc >= 2) then
        call get_command_argument(2, arg)
        read (arg,*,err=10) repeats
10      continue
    end if
    if (argc >= 3) then
        call get_command_argument(3, arg)
        read (arg,*,err=20) warmup
20      continue
    end if

    call read_sort_dump(trim(input_file), dim_id, npart, nx, ny, nz, rank_id, species_id, &
                        indx0, indy0, indz0, px0, py0, pz0, pvx0, pvy0, pvz0, pq0)

    print '(A)', '--- Sort Benchmark Dataset ---'
    print '(A,1X,I0)', 'dim        =', dim_id
    print '(A,1X,I0)', 'npart      =', npart
    print '(A,1X,I0,1X,I0,1X,I0)', 'grid dims   =', nx, ny, nz
    print '(A,1X,I0)', 'rank       =', rank_id
    print '(A,1X,I0)', 'species    =', species_id
    print '(A,1X,I0)', 'repeats    =', repeats
    print '(A,1X,I0)', 'warmup     =', warmup

    radix_bits_list = (/4, 6, 8, 10, 11, 12/)

    print '(A)', 'Starting variant gpu_two_pass_atomic ...'
    call run_bench_variant('gpu_two_pass_atomic', 1, 0, repeats, warmup, dim_id, npart, nx, ny, nz, &
                           indx0, indy0, indz0, px0, py0, pz0, pvx0, pvy0, pvz0, pq0)
    print '(A)', 'Starting variant gpu_fused_scatter ...'
    call run_bench_variant('gpu_fused_scatter', 2, 0, repeats, warmup, dim_id, npart, nx, ny, nz, &
                           indx0, indy0, indz0, px0, py0, pz0, pvx0, pvy0, pvz0, pq0)
    do rb = 1,size(radix_bits_list)
        write (*,'(A,I0,A)') 'Starting variant gpu_radix_lsd_',radix_bits_list(rb),'bit ...'
        call run_bench_variant('gpu_radix_lsd', 3, radix_bits_list(rb), repeats, warmup, dim_id, npart, nx, ny, nz, &
                               indx0, indy0, indz0, px0, py0, pz0, pvx0, pvy0, pvz0, pq0)
    end do

contains

subroutine read_sort_dump(path, dim_id, npart, nx, ny, nz, rank_id, species_id, &
                          indx, indy, indz, px, py, pz, pvx, pvy, pvz, pq)
    use iso_fortran_env, only: int32, real32
    implicit none
    character(len=*),intent(in) :: path
    integer,intent(out) :: dim_id, npart, nx, ny, nz, rank_id, species_id
    integer,allocatable,intent(out) :: indx(:), indy(:), indz(:)
    real(real32),allocatable,intent(out) :: px(:), py(:), pz(:), pvx(:), pvy(:), pvz(:), pq(:)

    integer :: u, ios
    character(len=8) :: magic
    integer(int32) :: version, d, np, nx32, ny32, nz32, rk, sp

    open (newunit=u, file=path, access='stream', form='unformatted', status='old', action='read', iostat=ios)
    if (ios /= 0) then
        print '(A,1X,A)', 'Failed to open file:', trim(path)
        stop 2
    end if

    read (u, iostat=ios) magic
    if (ios /= 0 .or. magic /= 'DHSORT1 ') then
        print '(A,1X,A)', 'Invalid sort dump file:', trim(path)
        close(u)
        stop 3
    end if

    read (u) version, d, np, nx32, ny32, nz32, rk, sp
    if (version /= 1_int32) then
        print '(A,1X,I0)', 'Unsupported dump version:', version
        close(u)
        stop 4
    end if

    dim_id = d
    npart = np
    nx = nx32
    ny = ny32
    nz = nz32
    rank_id = rk
    species_id = sp

    allocate(indx(npart), indy(npart), indz(npart))
    allocate(px(npart), py(npart), pz(npart), pvx(npart), pvy(npart), pvz(npart), pq(npart))

    read (u) indx
    if (dim_id >= 2) then
        read (u) indy
    else
        indy = 1
    end if
    if (dim_id == 3) then
        read (u) indz
    else
        indz = 1
    end if

    read (u) px
    if (dim_id >= 2) then
        read (u) py
    else
        py = 0.0_real32
    end if
    if (dim_id == 3) then
        read (u) pz
    else
        pz = 0.0_real32
    end if

    read (u) pvx
    read (u) pvy
    read (u) pvz
    read (u) pq

    close(u)
end subroutine read_sort_dump

subroutine run_bench_variant(name, variant, radix_bits_override, repeats, warmup, dim_id, npart, nx, ny, nz, &
                             indx0, indy0, indz0, px0, py0, pz0, pvx0, pvy0, pvz0, pq0)
    use iso_fortran_env, only: real32
    use omp_lib
    implicit none
    character(len=*),intent(in) :: name
    integer,intent(in) :: variant, radix_bits_override, repeats, warmup, dim_id, npart, nx, ny, nz
    integer,intent(in) :: indx0(:), indy0(:), indz0(:)
    real(real32),intent(in) :: px0(:), py0(:), pz0(:), pvx0(:), pvy0(:), pvz0(:), pq0(:)

    integer :: n_grid, iter, i, ix0, iy0, iz0, cell_idx, pos
    integer :: pass, bits_per_pass, radix_bins, radix_passes, bit_shift, radix_mask, b, max_key, key_bits, tmp
    integer :: total_iters, progress_step
    integer, parameter :: radix_chunks = 1024   ! radix scatter chunks; table is 4096 x radix_chunks (16 MB)
    integer :: ic, ilo, ihi, chunk_len, cnt, run_sum
    real(8) :: t0, t1, ts0, ts1, total_sec, avg_ms
    real(8) :: t_hist_zero_acc, t_hist_count_acc, t_prefix_acc, t_scatter_acc, t_gather_acc, t_writeback_acc
    real(8) :: t_hist_zero_pass, t_hist_count_pass, t_prefix_pass, t_scatter_pass
    real(real32) :: checksum

    integer, allocatable :: indx(:), indy(:), indz(:), dest_idx(:), counts(:), hist(:)
    integer, allocatable :: t_indx(:), t_indy(:), t_indz(:)
    integer, allocatable :: key_a(:), key_b(:), perm_a(:), perm_b(:), radix_hist(:), radix_offsets(:)
    integer, allocatable :: chunk_hist(:,:)
    real(real32), allocatable :: px(:), py(:), pz(:), pvx(:), pvy(:), pvz(:), pq(:)
    real(real32), allocatable :: t_px(:), t_py(:), t_pz(:), t_pvx(:), t_pvy(:), t_pvz(:), t_pq(:)

    n_grid = nx * ny * nz
    total_iters = warmup + repeats
    progress_step = max(1, total_iters/5)
    ix0 = minval(indx0)
    iy0 = minval(indy0)
    iz0 = minval(indz0)

    allocate(indx(npart), indy(npart), indz(npart), dest_idx(npart), counts(n_grid), hist(n_grid))
    allocate(t_indx(npart), t_indy(npart), t_indz(npart))
    allocate(key_a(npart), key_b(npart), perm_a(npart), perm_b(npart))
    allocate(radix_hist(4096), radix_offsets(4096), chunk_hist(4096, radix_chunks))
    allocate(px(npart), py(npart), pz(npart), pvx(npart), pvy(npart), pvz(npart), pq(npart))
    allocate(t_px(npart), t_py(npart), t_pz(npart), t_pvx(npart), t_pvy(npart), t_pvz(npart), t_pq(npart))

    !$omp target enter data map(to: indx0, indy0, indz0, px0, py0, pz0, pvx0, pvy0, pvz0, pq0)
    !$omp target enter data map(alloc: indx, indy, indz, dest_idx, counts, hist, t_indx, t_indy, t_indz)
    !$omp target enter data map(alloc: key_a, key_b, perm_a, perm_b, radix_hist, radix_offsets, chunk_hist)
    !$omp target enter data map(alloc: px, py, pz, pvx, pvy, pvz, pq, t_px, t_py, t_pz, t_pvx, t_pvy, t_pvz, t_pq)

    total_sec = 0.0d0
    t_hist_zero_acc = 0.0d0
    t_hist_count_acc = 0.0d0
    t_prefix_acc = 0.0d0
    t_scatter_acc = 0.0d0
    t_gather_acc = 0.0d0
    t_writeback_acc = 0.0d0
    do iter = 1, total_iters

        !$omp target teams distribute parallel do private(i)
        do i = 1, npart
            indx(i) = indx0(i)
            indy(i) = indy0(i)
            indz(i) = indz0(i)
            px(i) = px0(i)
            py(i) = py0(i)
            pz(i) = pz0(i)
            pvx(i) = pvx0(i)
            pvy(i) = pvy0(i)
            pvz(i) = pvz0(i)
            pq(i) = pq0(i)
        end do
        !$omp end target teams distribute parallel do

        t0 = omp_get_wtime()

        if (variant == 1 .or. variant == 2) then
            !$omp target teams distribute parallel do private(i)
            do i = 1, n_grid
                hist(i) = 0
            end do
            !$omp end target teams distribute parallel do

            !$omp target teams distribute parallel do private(i,cell_idx)
            do i = 1, npart
                if (dim_id == 1) then
                    cell_idx = (indx(i) - ix0) + 1
                else if (dim_id == 2) then
                    cell_idx = (indx(i) - ix0) + 1 + nx*(indy(i) - iy0)
                else
                    cell_idx = (indx(i) - ix0) + 1 + nx*(indy(i) - iy0) + nx*ny*(indz(i) - iz0)
                end if
                dest_idx(i) = cell_idx
                !$omp atomic update
                hist(cell_idx) = hist(cell_idx) + 1
            end do
            !$omp end target teams distribute parallel do

            !$omp target map(alloc: counts, hist) firstprivate(n_grid)
            counts(1) = 0
            do i = 2, n_grid
                counts(i) = counts(i-1) + hist(i-1)
            end do
            !$omp end target
        end if

        if (variant == 1) then
            !$omp target teams distribute parallel do private(i,cell_idx,pos)
            do i = 1, npart
                cell_idx = dest_idx(i)
                ! Capture-old-then-update: ifx turns update-then-capture into a slow CAS loop on Intel GPUs.
                ! See https://github.com/Migelo/ifx-omp-atomic-capture
                !$omp atomic capture
                pos = counts(cell_idx)
                counts(cell_idx) = counts(cell_idx) + 1
                !$omp end atomic
                pos = pos + 1
                dest_idx(i) = pos
            end do
            !$omp end target teams distribute parallel do

            !$omp target teams distribute parallel do private(i)
            do i = 1, npart
                t_indx(dest_idx(i)) = indx(i)
                t_indy(dest_idx(i)) = indy(i)
                t_indz(dest_idx(i)) = indz(i)
                t_px(dest_idx(i)) = px(i)
                t_py(dest_idx(i)) = py(i)
                t_pz(dest_idx(i)) = pz(i)
                t_pvx(dest_idx(i)) = pvx(i)
                t_pvy(dest_idx(i)) = pvy(i)
                t_pvz(dest_idx(i)) = pvz(i)
                t_pq(dest_idx(i)) = pq(i)
            end do
            !$omp end target teams distribute parallel do
        else if (variant == 2) then
            !$omp target teams distribute parallel do private(i,cell_idx,pos)
            do i = 1, npart
                cell_idx = dest_idx(i)
                !$omp atomic capture
                pos = counts(cell_idx)
                counts(cell_idx) = counts(cell_idx) + 1
                !$omp end atomic
                pos = pos + 1
                t_indx(pos) = indx(i)
                t_indy(pos) = indy(i)
                t_indz(pos) = indz(i)
                t_px(pos) = px(i)
                t_py(pos) = py(i)
                t_pz(pos) = pz(i)
                t_pvx(pos) = pvx(i)
                t_pvy(pos) = pvy(i)
                t_pvz(pos) = pvz(i)
                t_pq(pos) = pq(i)
            end do
            !$omp end target teams distribute parallel do
        else if (variant == 3) then
            bits_per_pass = radix_bits_override
            if (bits_per_pass <= 0) bits_per_pass = 8
            if (bits_per_pass > 12) bits_per_pass = 12
            radix_bins = ishft(1, bits_per_pass)
            radix_mask = radix_bins - 1
            ! Each LSD pass must be stable, which a parallel atomic scatter is not. So split the
            ! input into radix_chunks contiguous chunks: each chunk counts its own digits,
            ! a scan in bucket-major, chunk-minor order gives every (bucket, chunk) its start
            ! offset, and each chunk then scatters its own elements in index order. No atomics,
            ! and the result does not depend on thread count or scheduling.
            chunk_len = (npart + radix_chunks - 1)/radix_chunks

            max_key = 0
            !$omp target teams distribute parallel do private(i,cell_idx)
            do i = 1, npart
                if (dim_id == 1) then
                    cell_idx = (indx(i) - ix0)
                else if (dim_id == 2) then
                    cell_idx = (indx(i) - ix0) + nx*(indy(i) - iy0)
                else
                    cell_idx = (indx(i) - ix0) + nx*(indy(i) - iy0) + nx*ny*(indz(i) - iz0)
                end if
                key_a(i) = cell_idx
                perm_a(i) = i
            end do
            !$omp end target teams distribute parallel do
            !$omp target update from(key_a(1:npart))
            max_key = maxval(key_a(1:npart))
            key_bits = 1
            tmp = max_key
            do while (tmp > 0)
                key_bits = key_bits + 1
                tmp = ishft(tmp,-1)
            end do
            radix_passes = max(1,(key_bits + bits_per_pass - 1)/bits_per_pass)

            do pass = 1, radix_passes
                bit_shift = (pass - 1)*bits_per_pass
                ts0 = omp_get_wtime()
                !$omp target teams distribute parallel do collapse(2) private(ic,b)
                do ic = 1, radix_chunks
                    do b = 1, radix_bins
                        chunk_hist(b,ic) = 0
                    end do
                end do
                !$omp end target teams distribute parallel do
                ts1 = omp_get_wtime()
                t_hist_zero_pass = ts1 - ts0
                if (iter > warmup) t_hist_zero_acc = t_hist_zero_acc + (ts1 - ts0)

                ts0 = omp_get_wtime()
                if (mod(pass,2) == 1) then
                    !$omp target teams distribute parallel do private(ic,ilo,ihi,i,b)
                    do ic = 1, radix_chunks
                        ilo = (ic - 1)*chunk_len + 1
                        ihi = min(ic*chunk_len, npart)
                        do i = ilo, ihi
                            b = iand(ishft(key_a(i), -bit_shift), radix_mask) + 1
                            chunk_hist(b,ic) = chunk_hist(b,ic) + 1
                        end do
                    end do
                    !$omp end target teams distribute parallel do
                else
                    !$omp target teams distribute parallel do private(ic,ilo,ihi,i,b)
                    do ic = 1, radix_chunks
                        ilo = (ic - 1)*chunk_len + 1
                        ihi = min(ic*chunk_len, npart)
                        do i = ilo, ihi
                            b = iand(ishft(key_b(i), -bit_shift), radix_mask) + 1
                            chunk_hist(b,ic) = chunk_hist(b,ic) + 1
                        end do
                    end do
                    !$omp end target teams distribute parallel do
                end if
                ts1 = omp_get_wtime()
                t_hist_count_pass = ts1 - ts0
                if (iter > warmup) t_hist_count_acc = t_hist_count_acc + (ts1 - ts0)

                ts0 = omp_get_wtime()
                ! Per bucket: turn chunk counts into exclusive offsets within the bucket, and
                ! keep the bucket total; then scan the bucket totals into bucket start offsets.
                !$omp target teams distribute parallel do private(b,ic,cnt,run_sum)
                do b = 1, radix_bins
                    run_sum = 0
                    do ic = 1, radix_chunks
                        cnt = chunk_hist(b,ic)
                        chunk_hist(b,ic) = run_sum
                        run_sum = run_sum + cnt
                    end do
                    radix_hist(b) = run_sum
                end do
                !$omp end target teams distribute parallel do
                !$omp target map(alloc: radix_hist, radix_offsets) firstprivate(radix_bins)
                radix_offsets(1) = 0
                do b = 2, radix_bins
                    radix_offsets(b) = radix_offsets(b-1) + radix_hist(b-1)
                end do
                !$omp end target
                ts1 = omp_get_wtime()
                t_prefix_pass = ts1 - ts0
                if (iter > warmup) t_prefix_acc = t_prefix_acc + (ts1 - ts0)

                ts0 = omp_get_wtime()
                if (mod(pass,2) == 1) then
                    !$omp target teams distribute parallel do private(ic,ilo,ihi,i,b,pos)
                    do ic = 1, radix_chunks
                        ilo = (ic - 1)*chunk_len + 1
                        ihi = min(ic*chunk_len, npart)
                        do i = ilo, ihi
                            b = iand(ishft(key_a(i), -bit_shift), radix_mask) + 1
                            pos = radix_offsets(b) + chunk_hist(b,ic) + 1
                            chunk_hist(b,ic) = chunk_hist(b,ic) + 1
                            key_b(pos) = key_a(i)
                            perm_b(pos) = perm_a(i)
                        end do
                    end do
                    !$omp end target teams distribute parallel do
                else
                    !$omp target teams distribute parallel do private(ic,ilo,ihi,i,b,pos)
                    do ic = 1, radix_chunks
                        ilo = (ic - 1)*chunk_len + 1
                        ihi = min(ic*chunk_len, npart)
                        do i = ilo, ihi
                            b = iand(ishft(key_b(i), -bit_shift), radix_mask) + 1
                            pos = radix_offsets(b) + chunk_hist(b,ic) + 1
                            chunk_hist(b,ic) = chunk_hist(b,ic) + 1
                            key_a(pos) = key_b(i)
                            perm_a(pos) = perm_b(i)
                        end do
                    end do
                    !$omp end target teams distribute parallel do
                end if
                ts1 = omp_get_wtime()
                t_scatter_pass = ts1 - ts0
                if (iter > warmup) t_scatter_acc = t_scatter_acc + (ts1 - ts0)
                if (iter == warmup + 1) then
                    print '(A,1X,A,1X,A,I0,1X,A,I0,1X,A,F9.3,1X,A,F9.3,1X,A,F9.3,1X,A,F9.3)', &
                          'radix_pass_ms', trim(name), 'iter', iter, 'pass', pass, &
                          'hist_zero=', 1000.0d0*t_hist_zero_pass, 'hist_count=', 1000.0d0*t_hist_count_pass, &
                          'prefix=', 1000.0d0*t_prefix_pass, 'scatter=', 1000.0d0*t_scatter_pass
                end if
            end do

            ts0 = omp_get_wtime()
            if (mod(radix_passes,2) == 1) then
                !$omp target teams distribute parallel do private(i,pos)
                do i = 1, npart
                    pos = perm_b(i)
                    t_indx(i) = indx(pos)
                    t_indy(i) = indy(pos)
                    t_indz(i) = indz(pos)
                    t_px(i) = px(pos)
                    t_py(i) = py(pos)
                    t_pz(i) = pz(pos)
                    t_pvx(i) = pvx(pos)
                    t_pvy(i) = pvy(pos)
                    t_pvz(i) = pvz(pos)
                    t_pq(i) = pq(pos)
                end do
                !$omp end target teams distribute parallel do
            else
                !$omp target teams distribute parallel do private(i,pos)
                do i = 1, npart
                    pos = perm_a(i)
                    t_indx(i) = indx(pos)
                    t_indy(i) = indy(pos)
                    t_indz(i) = indz(pos)
                    t_px(i) = px(pos)
                    t_py(i) = py(pos)
                    t_pz(i) = pz(pos)
                    t_pvx(i) = pvx(pos)
                    t_pvy(i) = pvy(pos)
                    t_pvz(i) = pvz(pos)
                    t_pq(i) = pq(pos)
                end do
                !$omp end target teams distribute parallel do
            end if
            ts1 = omp_get_wtime()
            if (iter > warmup) t_gather_acc = t_gather_acc + (ts1 - ts0)
        else
            print '(A,1X,I0)', 'Unsupported variant:', variant
            stop 5
        end if

        ts0 = omp_get_wtime()
        !$omp target teams distribute parallel do private(i)
        do i = 1, npart
            indx(i) = t_indx(i)
            indy(i) = t_indy(i)
            indz(i) = t_indz(i)
            px(i) = t_px(i)
            py(i) = t_py(i)
            pz(i) = t_pz(i)
            pvx(i) = t_pvx(i)
            pvy(i) = t_pvy(i)
            pvz(i) = t_pvz(i)
            pq(i) = t_pq(i)
        end do
        !$omp end target teams distribute parallel do
        ts1 = omp_get_wtime()
        if (iter > warmup) t_writeback_acc = t_writeback_acc + (ts1 - ts0)

        t1 = omp_get_wtime()
        if (iter > warmup) total_sec = total_sec + (t1 - t0)
        if (iter == 1 .or. iter == warmup .or. iter == warmup + 1 .or. mod(iter,progress_step) == 0 .or. iter == total_iters) then
            print '(A,1X,A,1X,A,I0,A,I0,A,F9.3)', 'progress', trim(name), 'iter', iter, '/', total_iters, &
                  ' step_ms=', 1000.0d0*(t1-t0)
        end if
    end do

    checksum = 0.0_real32
    !$omp target update from(indx(1:min(npart,32)), px(1:min(npart,32)))
    do i = 1, min(npart,32)
        checksum = checksum + real(indx(i),real32) + px(i)
    end do

    avg_ms = 1000.0d0 * total_sec / real(max(repeats,1),8)
    if (variant == 3) then
        print '(A,1X,A,A,I0,1X,A,F10.3,1X,A,F10.3,1X,A,I0)', 'variant=', trim(name), '_', bits_per_pass, &
              'avg_ms=', avg_ms, 'checksum=', real(checksum,8), 'radix_passes=', radix_passes
        print '(A,1X,F10.3,1X,A,F10.3,1X,A,F10.3,1X,A,F10.3,1X,A,F10.3,1X,A,F10.3)', &
              'radix_stage_ms:', &
              1000.0d0*t_hist_zero_acc/real(max(repeats,1),8), 'hist_count=', &
              1000.0d0*t_hist_count_acc/real(max(repeats,1),8), 'prefix=', &
              1000.0d0*t_prefix_acc/real(max(repeats,1),8), 'scatter=', &
              1000.0d0*t_scatter_acc/real(max(repeats,1),8), 'gather=', &
              1000.0d0*t_gather_acc/real(max(repeats,1),8), 'writeback=', &
              1000.0d0*t_writeback_acc/real(max(repeats,1),8)
    else
        print '(A,1X,A,1X,A,F10.3,1X,A,F10.3)', 'variant=', trim(name), 'avg_ms=', avg_ms, 'checksum=', real(checksum,8)
    end if

    !$omp target exit data map(delete: indx0, indy0, indz0, px0, py0, pz0, pvx0, pvy0, pvz0, pq0)
    !$omp target exit data map(delete: indx, indy, indz, dest_idx, counts, hist, t_indx, t_indy, t_indz)
    !$omp target exit data map(delete: key_a, key_b, perm_a, perm_b, radix_hist, radix_offsets, chunk_hist)
    !$omp target exit data map(delete: px, py, pz, pvx, pvy, pvz, pq, t_px, t_py, t_pz, t_pvx, t_pvy, t_pvz, t_pq)

    deallocate(indx, indy, indz, dest_idx, counts, hist)
    deallocate(t_indx, t_indy, t_indz)
    deallocate(key_a, key_b, perm_a, perm_b, radix_hist, radix_offsets, chunk_hist)
    deallocate(px, py, pz, pvx, pvy, pvz, pq)
    deallocate(t_px, t_py, t_pz, t_pvx, t_pvy, t_pvz, t_pq)
end subroutine run_bench_variant

end program sort_bench_gpu
