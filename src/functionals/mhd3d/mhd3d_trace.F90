!===================================================================================================================================
! Copyright (c) 2025 GVEC Contributors, Max Planck Institute for Plasma Physics
! License: MIT
!===================================================================================================================================
#include "defines.FPP"

!===================================================================================================================================
!>
!!# Module **MHD3D trace**
!!
!! Plain-text dump of the discretisation, the initial state, the energy parts, the gradient and metric samples, for
!! comparing another equilibrium code with GVEC step by step. Switched on by the environment variable GVEC_TRACE_DIR
!! (output directory). GVEC_TRACE_NITER (default 3) sets up to which iteration the gradient and metric are written.
!! Serial runs only. Without GVEC_TRACE_DIR nothing is written and nothing changes.
!!
!===================================================================================================================================
MODULE MODgvec_MHD3D_trace
    USE MODgvec_Globals, ONLY: wp,abort,UNIT_stdOut,MPIroot,GETFREEUNIT
    IMPLICIT NONE
    PRIVATE
    PUBLIC :: trace_on,trace_grad,Wmag_trace,Wpres_trace
    PUBLIC :: trace_init,trace_open,trace_setup,trace_dofs,trace_iter,trace_keep,trace_force,trace_wants

    LOGICAL            :: trace_on   = .FALSE. !! tracing switched on
    LOGICAL            :: trace_grad = .FALSE. !! keep the gradient stages in the next EvalForce
    LOGICAL            :: initialized = .FALSE.
    CHARACTER(LEN=1024):: trace_dir = ''
    INTEGER            :: trace_niter = 3
    REAL(wp)           :: Wmag_trace  = 0.0_wp !! 1/2 int |B|^2 dV of the last EvalEnergy
    REAL(wp)           :: Wpres_trace = 0.0_wp !! mu_0/(gamma-1) int p dV of the last EvalEnergy
    !gradient stages: 1 = -dW/dc (raw), 2 = after axis/edge constraints
    REAL(wp),ALLOCATABLE :: g_X1(:,:,:),g_X2(:,:,:),g_LA(:,:,:)

CONTAINS

    !===================================================================================================================================
    !> Read the environment once
    !===================================================================================================================================
    SUBROUTINE trace_init()
        INTEGER :: stat,n
        CHARACTER(LEN=32) :: str
        IF(initialized) RETURN
        initialized=.TRUE.
        CALL GET_ENVIRONMENT_VARIABLE('GVEC_TRACE_DIR',trace_dir,length=n,status=stat)
        trace_on = (stat.EQ.0).AND.(n.GT.0)
        IF(.NOT.trace_on) RETURN
        CALL GET_ENVIRONMENT_VARIABLE('GVEC_TRACE_NITER',str,status=stat)
        IF(stat.EQ.0) READ(str,*) trace_niter
        CALL EXECUTE_COMMAND_LINE('mkdir -p "'//TRIM(trace_dir)//'"')
        SWRITE(UNIT_stdOut,'(4X,A)')'TRACE: writing to '//TRIM(trace_dir)
    END SUBROUTINE trace_init

    !===================================================================================================================================
    !> TRUE if the gradient and metric of iteration iter are written
    !===================================================================================================================================
    LOGICAL FUNCTION trace_wants(iter)
        INTEGER, INTENT(IN) :: iter
        trace_wants = trace_on.AND.(iter.LE.trace_niter)
    END FUNCTION trace_wants

    !===================================================================================================================================
    !> Open a file in the trace directory
    !===================================================================================================================================
    INTEGER FUNCTION trace_open(fname,append) RESULT(iu)
        CHARACTER(LEN=*), INTENT(IN) :: fname
        LOGICAL, OPTIONAL,INTENT(IN) :: append
        LOGICAL :: app
        app=.FALSE.
        IF(PRESENT(append)) app=append
        iu=GETFREEUNIT()
        IF(app)THEN
            OPEN(UNIT=iu,FILE=TRIM(trace_dir)//'/'//TRIM(fname),STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
        ELSE
            OPEN(UNIT=iu,FILE=TRIM(trace_dir)//'/'//TRIM(fname),STATUS='REPLACE',ACTION='WRITE')
        END IF
    END FUNCTION trace_open

    !===================================================================================================================================
    !> Write meta data, bases, axis constraints and profiles (after the bases and profiles are initialized)
    !===================================================================================================================================
    SUBROUTINE trace_setup()
        USE MODgvec_Globals,    ONLY: nRanks
        USE MODgvec_MHD3D_Vars, ONLY: X1_base,X2_base,LA_base,X1_BC_type,X2_BC_type,LA_BC_type,which_hmap,mu_0,gamm, &
                                      Phi_edge,minimize_tol,maxIter,start_dt,MinimizerType,PrecondType,dW_allowed, &
                                      iota_profile,pres_profile,Phi_profile,chi_profile
        INTEGER :: iu,iGP
        REAL(wp):: rho
        IF(.NOT.trace_on) RETURN
        IF(nRanks.GT.1) CALL abort(__STAMP__,'GVEC_TRACE_DIR is only supported for serial runs')
        iu=trace_open('meta.txt')
        WRITE(iu,'(A)')'# key value, GVEC trace, see FORMAT.md'
        WRITE(iu,'(A,I0)')     'nfp ',X1_base%f%nfp
        WRITE(iu,'(A,I0)')     'which_hmap ',which_hmap
        WRITE(iu,'(A,ES24.16)')'PhiEdge ',Phi_edge*2.0_wp*ACOS(-1.0_wp)
        WRITE(iu,'(A,ES24.16)')'mu_0 ',mu_0
        WRITE(iu,'(A,ES24.16)')'gamma ',gamm
        WRITE(iu,'(A,I0)')     'nElems ',X1_base%s%grid%nElems
        WRITE(iu,'(A,I0)')     'degGP ',X1_base%s%degGP
        WRITE(iu,'(A,2I6)')    'mn_nyq ',X1_base%f%mn_nyq
        WRITE(iu,'(A,ES24.16)')'minimize_tol ',minimize_tol
        WRITE(iu,'(A,I0)')     'maxIter ',maxIter
        WRITE(iu,'(A,ES24.16)')'start_dt ',start_dt
        WRITE(iu,'(A,ES24.16)')'dW_allowed ',dW_allowed
        WRITE(iu,'(A,I0)')     'MinimizerType ',MinimizerType
        WRITE(iu,'(A,I0)')     'PrecondType ',PrecondType
        CALL meta_base(iu,'X1',X1_base)
        CALL meta_base(iu,'X2',X2_base)
        CALL meta_base(iu,'LA',LA_base)
        CLOSE(iu)

        CALL write_sbase('X1',X1_base)
        CALL write_sbase('X2',X2_base)
        CALL write_sbase('LA',LA_base)
        CALL write_fbase('X1',X1_base)
        CALL write_fbase('X2',X2_base)
        CALL write_fbase('LA',LA_base)
        CALL write_bc('X1',X1_base,X1_BC_type)
        CALL write_bc('X2',X2_base,X2_BC_type)
        CALL write_bc('LA',LA_base,LA_BC_type)

        iu=trace_open('profiles.txt')
        WRITE(iu,'(A)')'# iGP rho w_GP Phi dPhi/drho dchi/drho iota p'
        DO iGP=1,X1_base%s%nGP
            rho=X1_base%s%s_GP(iGP)
            WRITE(iu,'(I6,7ES24.16)')iGP,rho,X1_base%s%w_GP(iGP),Phi_profile%eval_at_rho(rho), &
                 Phi_profile%eval_at_rho(rho,deriv=1),chi_profile%eval_at_rho(rho,deriv=1), &
                 iota_profile%eval_at_rho(rho),pres_profile%eval_at_rho(rho)
        END DO
        CLOSE(iu)

        iu=trace_open('iterations.txt')
        WRITE(iu,'(A)')'# iter dt W W_mag W_pres |F_X1| |F_X2| |F_LA|'
        CLOSE(iu)

    CONTAINS

        SUBROUTINE meta_base(iu,vname,b)
            USE MODgvec_base, ONLY: t_base
            INTEGER,          INTENT(IN) :: iu
            CHARACTER(LEN=2), INTENT(IN) :: vname
            CLASS(t_base),    INTENT(IN) :: b
            CHARACTER(LEN=8), PARAMETER  :: sc(3)=(/'sin   ','cos   ','sincos'/)
            WRITE(iu,'(A,I0)')vname//'_deg ',b%s%deg
            WRITE(iu,'(A,I0)')vname//'_continuity ',b%s%continuity
            WRITE(iu,'(A,I0)')vname//'_nBase ',b%s%nBase
            WRITE(iu,'(A,2I6)')vname//'_mn_max ',b%f%mn_max
            WRITE(iu,'(A,I0)')vname//'_modes ',b%f%modes
            WRITE(iu,'(A,A)')vname//'_sin_cos ',TRIM(sc(b%f%sin_cos))
            WRITE(iu,'(A,L1)')vname//'_exclude_mn_zero ',b%f%exclude_mn_zero
        END SUBROUTINE meta_base

        SUBROUTINE write_sbase(vname,b)
            USE MODgvec_base, ONLY: t_base
            CHARACTER(LEN=2), INTENT(IN) :: vname
            CLASS(t_base),    INTENT(IN) :: b
            INTEGER :: iu,iElem,j,i,iGP
            iu=trace_open('basis_s_'//vname//'.txt')
            WRITE(iu,'(A,4I6)')'# deg nElems nBase nGP: ',b%s%deg,b%s%grid%nElems,b%s%nBase,b%s%nGP
            WRITE(iu,'(A,*(ES24.16))')'# breaks: ',b%s%grid%sp(:)
            WRITE(iu,'(A,*(ES24.16))')'# greville: ',b%s%s_IP(:)
            WRITE(iu,'(A)')'# iGP rho_GP w_GP iElem iBase B dB/drho'
            DO iElem=1,b%s%grid%nElems
                DO j=0,b%s%degGP
                    iGP=(iElem-1)*(b%s%degGP+1)+1+j
                    DO i=0,b%s%deg
                        WRITE(iu,'(I6,2ES24.16,2I6,2ES24.16)')iGP,b%s%s_GP(iGP),b%s%w_GP(iGP),iElem,b%s%base_offset(iElem)+i, &
                                                            b%s%base_GP(j,i,iElem),b%s%base_ds_GP(j,i,iElem)
                    END DO
                END DO
            END DO
            CLOSE(iu)
        END SUBROUTINE write_sbase

        SUBROUTINE write_fbase(vname,b)
            USE MODgvec_base, ONLY: t_base
            CHARACTER(LEN=2), INTENT(IN) :: vname
            CLASS(t_base),    INTENT(IN) :: b
            INTEGER :: iu,iMode,i
            CHARACTER(LEN=3) :: tp
            iu=trace_open('basis_f_'//vname//'.txt')
            WRITE(iu,'(A,ES24.16)')'# d_thet: ',b%f%d_thet
            WRITE(iu,'(A,ES24.16)')'# d_zeta (full torus, includes nfp): ',b%f%d_zeta
            WRITE(iu,'(A)')'# mode iMode m n_times_nfp type 1/norm'
            DO iMode=1,b%f%modes
                tp=MERGE('sin','cos',iMode.LE.b%f%sin_range(2))
                WRITE(iu,'(A,3I6,1X,A,ES24.16)')'mode ',iMode,b%f%Xmn(:,iMode),tp,b%f%snorm_base(iMode)
            END DO
            WRITE(iu,'(A)')'# i_mn iMode theta zeta base dbase/dtheta dbase/dzeta'
            DO i=1,b%f%mn_IP
                DO iMode=1,b%f%modes
                    WRITE(iu,'(2I6,5ES24.16)')i,iMode,b%f%x_IP(:,i),b%f%base_IP(i,iMode),b%f%base_dthet_IP(i,iMode), &
                                               b%f%base_dzeta_IP(i,iMode)
                END DO
            END DO
            CLOSE(iu)
        END SUBROUTINE write_fbase

        SUBROUTINE write_bc(vname,b,bc)
            USE MODgvec_base, ONLY: t_base
            CHARACTER(LEN=2), INTENT(IN) :: vname
            CLASS(t_base),    INTENT(IN) :: b
            INTEGER,          INTENT(IN) :: bc(:,:)
            INTEGER :: iu,iMode,nD,i,deg
            iu=trace_open('bc_'//vname//'.txt')
            deg=b%s%deg
            WRITE(iu,'(A)')'# iMode m n BC_axis BC_edge nD_axis, then rows k=nD+1..deg+1: C(1:nD,k), with c(1:nD)=C*c(nD+1:deg+1)'
            DO iMode=1,b%f%modes
                nD=b%s%nDOF_BC(bc(BC_AXIS,iMode))
                WRITE(iu,'(A,6I6)')'mode ',iMode,b%f%Xmn(:,iMode),bc(BC_AXIS,iMode),bc(BC_EDGE,iMode),nD
                IF((bc(BC_AXIS,iMode).NE.BC_TYPE_OPEN).AND.(bc(BC_AXIS,iMode).NE.BC_TYPE_DIRICHLET))THEN
                    DO i=nD+1,deg+1
                        WRITE(iu,'(A,I6,*(ES24.16))')'C ',i,b%s%R_axis(i,1:nD,bc(BC_AXIS,iMode))
                    END DO
                END IF
            END DO
            CLOSE(iu)
        END SUBROUTINE write_bc

    END SUBROUTINE trace_setup

    !===================================================================================================================================
    !> Write all coefficients of a state
    !===================================================================================================================================
    SUBROUTINE trace_dofs(fname,U)
        USE MODgvec_MHD3D_Vars,    ONLY: X1_base,X2_base,LA_base
        USE MODgvec_sol_var_MHD3D, ONLY: t_sol_var_MHD3D
        CHARACTER(LEN=*),       INTENT(IN) :: fname
        CLASS(t_sol_var_MHD3D), INTENT(IN) :: U
        INTEGER :: iu
        IF(.NOT.trace_on) RETURN
        iu=trace_open(fname)
        WRITE(iu,'(A)')'# var iBase iMode m n_times_nfp coefficient'
        CALL wr('X1',X1_base%f%Xmn,U%X1)
        CALL wr('X2',X2_base%f%Xmn,U%X2)
        CALL wr('LA',LA_base%f%Xmn,U%LA)
        CLOSE(iu)
    CONTAINS
        SUBROUTINE wr(vname,Xmn,c)
            CHARACTER(LEN=2), INTENT(IN) :: vname
            INTEGER,          INTENT(IN) :: Xmn(:,:)
            REAL(wp),         INTENT(IN) :: c(:,:)
            INTEGER :: i,j
            DO j=1,SIZE(c,2); DO i=1,SIZE(c,1)
                WRITE(iu,'(A,4I6,ES24.16)')vname,i,j,Xmn(:,j),c(i,j)
                END DO; END DO
            END SUBROUTINE wr
        END SUBROUTINE trace_dofs

        !===================================================================================================================================
        !> Append one line per accepted iteration
        !===================================================================================================================================
        SUBROUTINE trace_iter(iter,dt,W,Fnorm)
            INTEGER,  INTENT(IN) :: iter
            REAL(wp), INTENT(IN) :: dt,W,Fnorm(3)
            INTEGER :: iu
            IF(.NOT.trace_on) RETURN
            iu=trace_open('iterations.txt',append=.TRUE.)
            WRITE(iu,'(I8,7ES24.16)')iter,dt,W,Wmag_trace,Wpres_trace,Fnorm
            CLOSE(iu)
        END SUBROUTINE trace_iter

        !===================================================================================================================================
        !> Keep a gradient stage of one variable (called inside EvalForce)
        !===================================================================================================================================
        SUBROUTINE trace_keep(ivar,stage,F)
            INTEGER,  INTENT(IN) :: ivar,stage
            REAL(wp), INTENT(IN) :: F(:,:)
            SELECT CASE(ivar)
            CASE(1)
                IF(.NOT.ALLOCATED(g_X1)) ALLOCATE(g_X1(SIZE(F,1),SIZE(F,2),2))
                g_X1(:,:,stage)=F
            CASE(2)
                IF(.NOT.ALLOCATED(g_X2)) ALLOCATE(g_X2(SIZE(F,1),SIZE(F,2),2))
                g_X2(:,:,stage)=F
            CASE(3)
                IF(.NOT.ALLOCATED(g_LA)) ALLOCATE(g_LA(SIZE(F,1),SIZE(F,2),2))
                g_LA(:,:,stage)=F
            END SELECT
        END SUBROUTINE trace_keep

        !===================================================================================================================================
        !> Write the kept gradient stages and the preconditioned force F
        !===================================================================================================================================
        SUBROUTINE trace_force(fname,F)
            USE MODgvec_MHD3D_Vars,    ONLY: X1_base,X2_base,LA_base
            USE MODgvec_sol_var_MHD3D, ONLY: t_sol_var_MHD3D
            CHARACTER(LEN=*),       INTENT(IN) :: fname
            CLASS(t_sol_var_MHD3D), INTENT(IN) :: F
            INTEGER :: iu
            IF(.NOT.trace_on) RETURN
            IF(.NOT.(ALLOCATED(g_X1).AND.ALLOCATED(g_X2).AND.ALLOCATED(g_LA))) RETURN
            iu=trace_open(fname)
            WRITE(iu,'(A)')'# var iBase iMode m n_times_nfp  -dW/dc  constrained  preconditioned'
            CALL wr('X1',X1_base%f%Xmn,g_X1,F%X1)
            CALL wr('X2',X2_base%f%Xmn,g_X2,F%X2)
            CALL wr('LA',LA_base%f%Xmn,g_LA,F%LA)
            CLOSE(iu)
        CONTAINS
            SUBROUTINE wr(vname,Xmn,g,c)
                CHARACTER(LEN=2), INTENT(IN) :: vname
                INTEGER,          INTENT(IN) :: Xmn(:,:)
                REAL(wp),         INTENT(IN) :: g(:,:,:),c(:,:)
                INTEGER :: i,j
                DO j=1,SIZE(c,2); DO i=1,SIZE(c,1)
                    WRITE(iu,'(A,4I6,3ES24.16)')vname,i,j,Xmn(:,j),g(i,j,1),g(i,j,2),c(i,j)
                    END DO; END DO
                END SUBROUTINE wr
            END SUBROUTINE trace_force

        END MODULE MODgvec_MHD3D_trace
