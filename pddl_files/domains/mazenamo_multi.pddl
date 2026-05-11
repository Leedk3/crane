(define (domain mazenamo_multi)
    (:requirements :strips :typing)
    (:types obstacle robot pos)
    (:predicates
        ; Obstacle stacking state
        (upon ?o1 - obstacle ?o2 - obstacle)
        (onGround ?o - obstacle)
        (clear ?o - obstacle)

        ; Per-robot carry state  (handempty is now per-robot)
        (holding ?r - robot ?o - obstacle)
        (handempty ?r - robot)

        ; Per-robot direction
        (dirIsUp ?r - robot)
        (dirIsDown ?r - robot)
        (dirIsLeft ?r - robot)
        (dirIsRight ?r - robot)

        ; Position occupancy
        ; posEmpty = no robot AND no obstacle at this position
        (rAt ?r - robot ?p - pos)
        (oAt ?o - obstacle ?p - pos)
        (posEmpty ?p - pos)

        ; Grid adjacency
        (upTo ?p1 - pos ?p2 - pos)      ; p1 is directly above p2
        (downTo ?p1 - pos ?p2 - pos)    ; p1 is directly below p2
        (leftTo ?p1 - pos ?p2 - pos)    ; p1 is directly left of p2
        (rightTo ?p1 - pos ?p2 - pos)   ; p1 is directly right of p2

        ; Obstacle properties
        (isHeavy ?o - obstacle)
        (isLight ?o - obstacle)
        (isExtraHeavy ?o - obstacle)     ; requires two robots to move
        (isMoveable ?o - obstacle)
    )

    ; -----------------------------------------------------------------------
    ; TURN LEFT (direction change only, no position change)
    ; -----------------------------------------------------------------------
    (:action TurnLeftWhenUp
        :parameters (?r - robot)
        :precondition (and (dirIsUp ?r))
        :effect (and (dirIsLeft ?r) (not (dirIsUp ?r)))
    )
    (:action TurnLeftWhenDown
        :parameters (?r - robot)
        :precondition (and (dirIsDown ?r))
        :effect (and (dirIsRight ?r) (not (dirIsDown ?r)))
    )
    (:action TurnLeftWhenLeft
        :parameters (?r - robot)
        :precondition (and (dirIsLeft ?r))
        :effect (and (dirIsDown ?r) (not (dirIsLeft ?r)))
    )
    (:action TurnLeftWhenRight
        :parameters (?r - robot)
        :precondition (and (dirIsRight ?r))
        :effect (and (dirIsUp ?r) (not (dirIsRight ?r)))
    )

    ; -----------------------------------------------------------------------
    ; TURN RIGHT
    ; -----------------------------------------------------------------------
    (:action TurnRightWhenUp
        :parameters (?r - robot)
        :precondition (and (dirIsUp ?r))
        :effect (and (dirIsRight ?r) (not (dirIsUp ?r)))
    )
    (:action TurnRightWhenDown
        :parameters (?r - robot)
        :precondition (and (dirIsDown ?r))
        :effect (and (dirIsLeft ?r) (not (dirIsDown ?r)))
    )
    (:action TurnRightWhenLeft
        :parameters (?r - robot)
        :precondition (and (dirIsLeft ?r))
        :effect (and (dirIsUp ?r) (not (dirIsLeft ?r)))
    )
    (:action TurnRightWhenRight
        :parameters (?r - robot)
        :precondition (and (dirIsRight ?r))
        :effect (and (dirIsDown ?r) (not (dirIsRight ?r)))
    )

    ; -----------------------------------------------------------------------
    ; MOVE FORWARD
    ; posEmpty is updated: p1 freed, p2 occupied by robot
    ; -----------------------------------------------------------------------
    (:action MoveForwardWhenUp
        :parameters (?r - robot ?p1 - pos ?p2 - pos)
        :precondition (and
            (dirIsUp ?r)
            (rAt ?r ?p1)
            (upTo ?p2 ?p1)
            (posEmpty ?p2)
        )
        :effect (and
            (rAt ?r ?p2)
            (not (rAt ?r ?p1))
            (posEmpty ?p1)
            (not (posEmpty ?p2))
        )
    )
    (:action MoveForwardWhenDown
        :parameters (?r - robot ?p1 - pos ?p2 - pos)
        :precondition (and
            (dirIsDown ?r)
            (rAt ?r ?p1)
            (downTo ?p2 ?p1)
            (posEmpty ?p2)
        )
        :effect (and
            (rAt ?r ?p2)
            (not (rAt ?r ?p1))
            (posEmpty ?p1)
            (not (posEmpty ?p2))
        )
    )
    (:action MoveForwardWhenLeft
        :parameters (?r - robot ?p1 - pos ?p2 - pos)
        :precondition (and
            (dirIsLeft ?r)
            (rAt ?r ?p1)
            (leftTo ?p2 ?p1)
            (posEmpty ?p2)
        )
        :effect (and
            (rAt ?r ?p2)
            (not (rAt ?r ?p1))
            (posEmpty ?p1)
            (not (posEmpty ?p2))
        )
    )
    (:action MoveForwardWhenRight
        :parameters (?r - robot ?p1 - pos ?p2 - pos)
        :precondition (and
            (dirIsRight ?r)
            (rAt ?r ?p1)
            (rightTo ?p2 ?p1)
            (posEmpty ?p2)
        )
        :effect (and
            (rAt ?r ?p2)
            (not (rAt ?r ?p1))
            (posEmpty ?p1)
            (not (posEmpty ?p2))
        )
    )

    ; -----------------------------------------------------------------------
    ; PUSH OBSTACLE (single robot, only heavy or light — NOT extra-heavy)
    ; p1: robot source (freed), p2: robot dest / box source (unchanged),
    ; p3: box dest (occupied).
    ; -----------------------------------------------------------------------
    (:action PushObstacleWhenUp
        :parameters (?r - robot ?o - obstacle ?p1 - pos ?p2 - pos ?p3 - pos)
        :precondition (and
            (dirIsUp ?r)
            (rAt ?r ?p1)
            (oAt ?o ?p2)
            (upTo ?p2 ?p1)
            (upTo ?p3 ?p2)
            (posEmpty ?p3)
            (handempty ?r)
            (onGround ?o)
            (clear ?o)
            (isMoveable ?o)
            (not (isExtraHeavy ?o))
        )
        :effect (and
            (oAt ?o ?p3)
            (not (oAt ?o ?p2))
            (not (posEmpty ?p3))
            (posEmpty ?p1)
            (rAt ?r ?p2)
            (not (rAt ?r ?p1))
        )
    )
    (:action PushObstacleWhenDown
        :parameters (?r - robot ?o - obstacle ?p1 - pos ?p2 - pos ?p3 - pos)
        :precondition (and
            (dirIsDown ?r)
            (rAt ?r ?p1)
            (oAt ?o ?p2)
            (downTo ?p2 ?p1)
            (downTo ?p3 ?p2)
            (posEmpty ?p3)
            (handempty ?r)
            (onGround ?o)
            (clear ?o)
            (isMoveable ?o)
            (not (isExtraHeavy ?o))
        )
        :effect (and
            (oAt ?o ?p3)
            (not (oAt ?o ?p2))
            (not (posEmpty ?p3))
            (posEmpty ?p1)
            (rAt ?r ?p2)
            (not (rAt ?r ?p1))
        )
    )
    (:action PushObstacleWhenLeft
        :parameters (?r - robot ?o - obstacle ?p1 - pos ?p2 - pos ?p3 - pos)
        :precondition (and
            (dirIsLeft ?r)
            (rAt ?r ?p1)
            (oAt ?o ?p2)
            (leftTo ?p2 ?p1)
            (leftTo ?p3 ?p2)
            (posEmpty ?p3)
            (handempty ?r)
            (onGround ?o)
            (clear ?o)
            (isMoveable ?o)
            (not (isExtraHeavy ?o))
        )
        :effect (and
            (oAt ?o ?p3)
            (not (oAt ?o ?p2))
            (not (posEmpty ?p3))
            (posEmpty ?p1)
            (rAt ?r ?p2)
            (not (rAt ?r ?p1))
        )
    )
    (:action PushObstacleWhenRight
        :parameters (?r - robot ?o - obstacle ?p1 - pos ?p2 - pos ?p3 - pos)
        :precondition (and
            (dirIsRight ?r)
            (rAt ?r ?p1)
            (oAt ?o ?p2)
            (rightTo ?p2 ?p1)
            (rightTo ?p3 ?p2)
            (posEmpty ?p3)
            (handempty ?r)
            (onGround ?o)
            (clear ?o)
            (isMoveable ?o)
            (not (isExtraHeavy ?o))
        )
        :effect (and
            (oAt ?o ?p3)
            (not (oAt ?o ?p2))
            (not (posEmpty ?p3))
            (posEmpty ?p1)
            (rAt ?r ?p2)
            (not (rAt ?r ?p1))
        )
    )

    ; -----------------------------------------------------------------------
    ; COOP PUSH TRAIN — both robots push extra-heavy box from behind
    ;
    ;   r2 → r1 → box → dest   (all face same direction, e.g., "up")
    ;
    ; After: r2 moves to r1's old pos, r1 moves to box's old pos, box moves to dest.
    ; posEmpty: p_r2 freed, p_dest occupied.  p_r1 and p_box remain occupied.
    ; -----------------------------------------------------------------------
    (:action CoopPushTrainWhenUp
        :parameters (?r1 - robot ?r2 - robot ?o - obstacle
                     ?p_r2 - pos ?p_r1 - pos ?p_box - pos ?p_dest - pos)
        :precondition (and
            (dirIsUp ?r1)
            (dirIsUp ?r2)
            (rAt ?r1 ?p_r1)
            (rAt ?r2 ?p_r2)
            (oAt ?o ?p_box)
            (upTo ?p_r1 ?p_r2)
            (upTo ?p_box ?p_r1)
            (upTo ?p_dest ?p_box)
            (posEmpty ?p_dest)
            (handempty ?r1)
            (handempty ?r2)
            (isExtraHeavy ?o)
            (isMoveable ?o)
            (onGround ?o)
            (clear ?o)
        )
        :effect (and
            (rAt ?r1 ?p_box)   (not (rAt ?r1 ?p_r1))
            (rAt ?r2 ?p_r1)    (not (rAt ?r2 ?p_r2))
            (oAt ?o ?p_dest)   (not (oAt ?o ?p_box))
            (posEmpty ?p_r2)
            (not (posEmpty ?p_dest))
        )
    )
    (:action CoopPushTrainWhenDown
        :parameters (?r1 - robot ?r2 - robot ?o - obstacle
                     ?p_r2 - pos ?p_r1 - pos ?p_box - pos ?p_dest - pos)
        :precondition (and
            (dirIsDown ?r1)
            (dirIsDown ?r2)
            (rAt ?r1 ?p_r1)
            (rAt ?r2 ?p_r2)
            (oAt ?o ?p_box)
            (downTo ?p_r1 ?p_r2)
            (downTo ?p_box ?p_r1)
            (downTo ?p_dest ?p_box)
            (posEmpty ?p_dest)
            (handempty ?r1)
            (handempty ?r2)
            (isExtraHeavy ?o)
            (isMoveable ?o)
            (onGround ?o)
            (clear ?o)
        )
        :effect (and
            (rAt ?r1 ?p_box)   (not (rAt ?r1 ?p_r1))
            (rAt ?r2 ?p_r1)    (not (rAt ?r2 ?p_r2))
            (oAt ?o ?p_dest)   (not (oAt ?o ?p_box))
            (posEmpty ?p_r2)
            (not (posEmpty ?p_dest))
        )
    )
    (:action CoopPushTrainWhenLeft
        :parameters (?r1 - robot ?r2 - robot ?o - obstacle
                     ?p_r2 - pos ?p_r1 - pos ?p_box - pos ?p_dest - pos)
        :precondition (and
            (dirIsLeft ?r1)
            (dirIsLeft ?r2)
            (rAt ?r1 ?p_r1)
            (rAt ?r2 ?p_r2)
            (oAt ?o ?p_box)
            (leftTo ?p_r1 ?p_r2)
            (leftTo ?p_box ?p_r1)
            (leftTo ?p_dest ?p_box)
            (posEmpty ?p_dest)
            (handempty ?r1)
            (handempty ?r2)
            (isExtraHeavy ?o)
            (isMoveable ?o)
            (onGround ?o)
            (clear ?o)
        )
        :effect (and
            (rAt ?r1 ?p_box)   (not (rAt ?r1 ?p_r1))
            (rAt ?r2 ?p_r1)    (not (rAt ?r2 ?p_r2))
            (oAt ?o ?p_dest)   (not (oAt ?o ?p_box))
            (posEmpty ?p_r2)
            (not (posEmpty ?p_dest))
        )
    )
    (:action CoopPushTrainWhenRight
        :parameters (?r1 - robot ?r2 - robot ?o - obstacle
                     ?p_r2 - pos ?p_r1 - pos ?p_box - pos ?p_dest - pos)
        :precondition (and
            (dirIsRight ?r1)
            (dirIsRight ?r2)
            (rAt ?r1 ?p_r1)
            (rAt ?r2 ?p_r2)
            (oAt ?o ?p_box)
            (rightTo ?p_r1 ?p_r2)
            (rightTo ?p_box ?p_r1)
            (rightTo ?p_dest ?p_box)
            (posEmpty ?p_dest)
            (handempty ?r1)
            (handempty ?r2)
            (isExtraHeavy ?o)
            (isMoveable ?o)
            (onGround ?o)
            (clear ?o)
        )
        :effect (and
            (rAt ?r1 ?p_box)   (not (rAt ?r1 ?p_r1))
            (rAt ?r2 ?p_r1)    (not (rAt ?r2 ?p_r2))
            (oAt ?o ?p_dest)   (not (oAt ?o ?p_box))
            (posEmpty ?p_r2)
            (not (posEmpty ?p_dest))
        )
    )

    ; -----------------------------------------------------------------------
    ; COOP CARRY SANDWICH — robots on opposite sides of box, carry it together
    ;
    ; Going "up":
    ;   dest (empty above r1_front)
    ;   r1_front  (faces DOWN, toward box)
    ;   box       (extra-heavy)
    ;   r2_back   (faces UP, toward box)
    ;
    ; After: whole assembly shifts up one step.
    ;   r1_front → dest,  box → p_r1,  r2_back → p_box
    ;   posEmpty: p_r2 freed, p_dest occupied.
    ; -----------------------------------------------------------------------
    (:action CoopCarrySandwichWhenUp
        :parameters (?r1_front - robot ?r2_back - robot ?o - obstacle
                     ?p_dest - pos ?p_r1 - pos ?p_box - pos ?p_r2 - pos)
        :precondition (and
            (dirIsDown ?r1_front)
            (dirIsUp ?r2_back)
            (rAt ?r1_front ?p_r1)
            (rAt ?r2_back ?p_r2)
            (oAt ?o ?p_box)
            (upTo ?p_r1 ?p_box)
            (upTo ?p_box ?p_r2)
            (upTo ?p_dest ?p_r1)
            (posEmpty ?p_dest)
            (handempty ?r1_front)
            (handempty ?r2_back)
            (isExtraHeavy ?o)
            (isMoveable ?o)
            (onGround ?o)
            (clear ?o)
        )
        :effect (and
            (rAt ?r1_front ?p_dest)  (not (rAt ?r1_front ?p_r1))
            (rAt ?r2_back ?p_box)    (not (rAt ?r2_back ?p_r2))
            (oAt ?o ?p_r1)           (not (oAt ?o ?p_box))
            (posEmpty ?p_r2)
            (not (posEmpty ?p_dest))
        )
    )
    (:action CoopCarrySandwichWhenDown
        :parameters (?r1_front - robot ?r2_back - robot ?o - obstacle
                     ?p_dest - pos ?p_r1 - pos ?p_box - pos ?p_r2 - pos)
        :precondition (and
            (dirIsUp ?r1_front)
            (dirIsDown ?r2_back)
            (rAt ?r1_front ?p_r1)
            (rAt ?r2_back ?p_r2)
            (oAt ?o ?p_box)
            (downTo ?p_r1 ?p_box)
            (downTo ?p_box ?p_r2)
            (downTo ?p_dest ?p_r1)
            (posEmpty ?p_dest)
            (handempty ?r1_front)
            (handempty ?r2_back)
            (isExtraHeavy ?o)
            (isMoveable ?o)
            (onGround ?o)
            (clear ?o)
        )
        :effect (and
            (rAt ?r1_front ?p_dest)  (not (rAt ?r1_front ?p_r1))
            (rAt ?r2_back ?p_box)    (not (rAt ?r2_back ?p_r2))
            (oAt ?o ?p_r1)           (not (oAt ?o ?p_box))
            (posEmpty ?p_r2)
            (not (posEmpty ?p_dest))
        )
    )
    (:action CoopCarrySandwichWhenLeft
        :parameters (?r1_front - robot ?r2_back - robot ?o - obstacle
                     ?p_dest - pos ?p_r1 - pos ?p_box - pos ?p_r2 - pos)
        :precondition (and
            (dirIsRight ?r1_front)
            (dirIsLeft ?r2_back)
            (rAt ?r1_front ?p_r1)
            (rAt ?r2_back ?p_r2)
            (oAt ?o ?p_box)
            (leftTo ?p_r1 ?p_box)
            (leftTo ?p_box ?p_r2)
            (leftTo ?p_dest ?p_r1)
            (posEmpty ?p_dest)
            (handempty ?r1_front)
            (handempty ?r2_back)
            (isExtraHeavy ?o)
            (isMoveable ?o)
            (onGround ?o)
            (clear ?o)
        )
        :effect (and
            (rAt ?r1_front ?p_dest)  (not (rAt ?r1_front ?p_r1))
            (rAt ?r2_back ?p_box)    (not (rAt ?r2_back ?p_r2))
            (oAt ?o ?p_r1)           (not (oAt ?o ?p_box))
            (posEmpty ?p_r2)
            (not (posEmpty ?p_dest))
        )
    )
    (:action CoopCarrySandwichWhenRight
        :parameters (?r1_front - robot ?r2_back - robot ?o - obstacle
                     ?p_dest - pos ?p_r1 - pos ?p_box - pos ?p_r2 - pos)
        :precondition (and
            (dirIsLeft ?r1_front)
            (dirIsRight ?r2_back)
            (rAt ?r1_front ?p_r1)
            (rAt ?r2_back ?p_r2)
            (oAt ?o ?p_box)
            (rightTo ?p_r1 ?p_box)
            (rightTo ?p_box ?p_r2)
            (rightTo ?p_dest ?p_r1)
            (posEmpty ?p_dest)
            (handempty ?r1_front)
            (handempty ?r2_back)
            (isExtraHeavy ?o)
            (isMoveable ?o)
            (onGround ?o)
            (clear ?o)
        )
        :effect (and
            (rAt ?r1_front ?p_dest)  (not (rAt ?r1_front ?p_r1))
            (rAt ?r2_back ?p_box)    (not (rAt ?r2_back ?p_r2))
            (oAt ?o ?p_r1)           (not (oAt ?o ?p_box))
            (posEmpty ?p_r2)
            (not (posEmpty ?p_dest))
        )
    )

    ; -----------------------------------------------------------------------
    ; PICKUP FROM GROUND  (light boxes only, per-robot handempty)
    ; -----------------------------------------------------------------------
    (:action PickUpFromGroundWhenUp
        :parameters (?r - robot ?o - obstacle ?p1 - pos ?p2 - pos)
        :precondition (and
            (dirIsUp ?r)
            (rAt ?r ?p1)
            (oAt ?o ?p2)
            (upTo ?p2 ?p1)
            (handempty ?r)
            (onGround ?o)
            (clear ?o)
            (isMoveable ?o)
            (isLight ?o)
        )
        :effect (and
            (holding ?r ?o)
            (not (oAt ?o ?p2))
            (posEmpty ?p2)
            (not (handempty ?r))
            (not (onGround ?o))
        )
    )
    (:action PickUpFromGroundWhenDown
        :parameters (?r - robot ?o - obstacle ?p1 - pos ?p2 - pos)
        :precondition (and
            (dirIsDown ?r)
            (rAt ?r ?p1)
            (oAt ?o ?p2)
            (downTo ?p2 ?p1)
            (handempty ?r)
            (onGround ?o)
            (clear ?o)
            (isMoveable ?o)
            (isLight ?o)
        )
        :effect (and
            (holding ?r ?o)
            (not (oAt ?o ?p2))
            (posEmpty ?p2)
            (not (handempty ?r))
            (not (onGround ?o))
        )
    )
    (:action PickUpFromGroundWhenLeft
        :parameters (?r - robot ?o - obstacle ?p1 - pos ?p2 - pos)
        :precondition (and
            (dirIsLeft ?r)
            (rAt ?r ?p1)
            (oAt ?o ?p2)
            (leftTo ?p2 ?p1)
            (handempty ?r)
            (onGround ?o)
            (clear ?o)
            (isMoveable ?o)
            (isLight ?o)
        )
        :effect (and
            (holding ?r ?o)
            (not (oAt ?o ?p2))
            (posEmpty ?p2)
            (not (handempty ?r))
            (not (onGround ?o))
        )
    )
    (:action PickUpFromGroundWhenRight
        :parameters (?r - robot ?o - obstacle ?p1 - pos ?p2 - pos)
        :precondition (and
            (dirIsRight ?r)
            (rAt ?r ?p1)
            (oAt ?o ?p2)
            (rightTo ?p2 ?p1)
            (handempty ?r)
            (onGround ?o)
            (clear ?o)
            (isMoveable ?o)
            (isLight ?o)
        )
        :effect (and
            (holding ?r ?o)
            (not (oAt ?o ?p2))
            (posEmpty ?p2)
            (not (handempty ?r))
            (not (onGround ?o))
        )
    )

    ; -----------------------------------------------------------------------
    ; PICKUP FROM OBSTACLE  (light on top of heavy)
    ; -----------------------------------------------------------------------
    (:action PickUpFromObstacleWhenUp
        :parameters (?r - robot ?o1 - obstacle ?o2 - obstacle ?p1 - pos ?p2 - pos)
        :precondition (and
            (dirIsUp ?r)
            (rAt ?r ?p1)
            (oAt ?o1 ?p2)
            (oAt ?o2 ?p2)
            (upon ?o1 ?o2)
            (upTo ?p2 ?p1)
            (handempty ?r)
            (clear ?o1)
            (isMoveable ?o1)
            (isLight ?o1)
        )
        :effect (and
            (holding ?r ?o1)
            (not (oAt ?o1 ?p2))
            (not (upon ?o1 ?o2))
            (clear ?o2)
            (not (handempty ?r))
        )
    )
    (:action PickUpFromObstacleWhenDown
        :parameters (?r - robot ?o1 - obstacle ?o2 - obstacle ?p1 - pos ?p2 - pos)
        :precondition (and
            (dirIsDown ?r)
            (rAt ?r ?p1)
            (oAt ?o1 ?p2)
            (oAt ?o2 ?p2)
            (upon ?o1 ?o2)
            (downTo ?p2 ?p1)
            (handempty ?r)
            (clear ?o1)
            (isMoveable ?o1)
            (isLight ?o1)
        )
        :effect (and
            (holding ?r ?o1)
            (not (oAt ?o1 ?p2))
            (not (upon ?o1 ?o2))
            (clear ?o2)
            (not (handempty ?r))
        )
    )
    (:action PickUpFromObstacleWhenLeft
        :parameters (?r - robot ?o1 - obstacle ?o2 - obstacle ?p1 - pos ?p2 - pos)
        :precondition (and
            (dirIsLeft ?r)
            (rAt ?r ?p1)
            (oAt ?o1 ?p2)
            (oAt ?o2 ?p2)
            (upon ?o1 ?o2)
            (leftTo ?p2 ?p1)
            (handempty ?r)
            (clear ?o1)
            (isMoveable ?o1)
            (isLight ?o1)
        )
        :effect (and
            (holding ?r ?o1)
            (not (oAt ?o1 ?p2))
            (not (upon ?o1 ?o2))
            (clear ?o2)
            (not (handempty ?r))
        )
    )
    (:action PickUpFromObstacleWhenRight
        :parameters (?r - robot ?o1 - obstacle ?o2 - obstacle ?p1 - pos ?p2 - pos)
        :precondition (and
            (dirIsRight ?r)
            (rAt ?r ?p1)
            (oAt ?o1 ?p2)
            (oAt ?o2 ?p2)
            (upon ?o1 ?o2)
            (rightTo ?p2 ?p1)
            (handempty ?r)
            (clear ?o1)
            (isMoveable ?o1)
            (isLight ?o1)
        )
        :effect (and
            (holding ?r ?o1)
            (not (oAt ?o1 ?p2))
            (not (upon ?o1 ?o2))
            (clear ?o2)
            (not (handempty ?r))
        )
    )

    ; -----------------------------------------------------------------------
    ; PLACE ON GROUND
    ; -----------------------------------------------------------------------
    (:action PlaceOnGroundWhenUp
        :parameters (?r - robot ?o - obstacle ?p1 - pos ?p2 - pos)
        :precondition (and
            (dirIsUp ?r)
            (rAt ?r ?p1)
            (holding ?r ?o)
            (upTo ?p2 ?p1)
            (posEmpty ?p2)
        )
        :effect (and
            (oAt ?o ?p2)
            (not (posEmpty ?p2))
            (not (holding ?r ?o))
            (handempty ?r)
            (onGround ?o)
        )
    )
    (:action PlaceOnGroundWhenDown
        :parameters (?r - robot ?o - obstacle ?p1 - pos ?p2 - pos)
        :precondition (and
            (dirIsDown ?r)
            (rAt ?r ?p1)
            (holding ?r ?o)
            (downTo ?p2 ?p1)
            (posEmpty ?p2)
        )
        :effect (and
            (oAt ?o ?p2)
            (not (posEmpty ?p2))
            (not (holding ?r ?o))
            (handempty ?r)
            (onGround ?o)
        )
    )
    (:action PlaceOnGroundWhenLeft
        :parameters (?r - robot ?o - obstacle ?p1 - pos ?p2 - pos)
        :precondition (and
            (dirIsLeft ?r)
            (rAt ?r ?p1)
            (holding ?r ?o)
            (leftTo ?p2 ?p1)
            (posEmpty ?p2)
        )
        :effect (and
            (oAt ?o ?p2)
            (not (posEmpty ?p2))
            (not (holding ?r ?o))
            (handempty ?r)
            (onGround ?o)
        )
    )
    (:action PlaceOnGroundWhenRight
        :parameters (?r - robot ?o - obstacle ?p1 - pos ?p2 - pos)
        :precondition (and
            (dirIsRight ?r)
            (rAt ?r ?p1)
            (holding ?r ?o)
            (rightTo ?p2 ?p1)
            (posEmpty ?p2)
        )
        :effect (and
            (oAt ?o ?p2)
            (not (posEmpty ?p2))
            (not (holding ?r ?o))
            (handempty ?r)
            (onGround ?o)
        )
    )

    ; -----------------------------------------------------------------------
    ; PLACE ON OBSTACLE  (light on top of heavy)
    ; -----------------------------------------------------------------------
    (:action PlaceOnObstacleWhenUp
        :parameters (?r - robot ?o1 - obstacle ?o2 - obstacle ?p1 - pos ?p2 - pos)
        :precondition (and
            (dirIsUp ?r)
            (rAt ?r ?p1)
            (oAt ?o2 ?p2)
            (holding ?r ?o1)
            (upTo ?p2 ?p1)
            (clear ?o2)
            (isHeavy ?o2)
        )
        :effect (and
            (oAt ?o1 ?p2)
            (not (holding ?r ?o1))
            (handempty ?r)
            (not (clear ?o2))
            (upon ?o1 ?o2)
        )
    )
    (:action PlaceOnObstacleWhenDown
        :parameters (?r - robot ?o1 - obstacle ?o2 - obstacle ?p1 - pos ?p2 - pos)
        :precondition (and
            (dirIsDown ?r)
            (rAt ?r ?p1)
            (oAt ?o2 ?p2)
            (holding ?r ?o1)
            (downTo ?p2 ?p1)
            (clear ?o2)
            (isHeavy ?o2)
        )
        :effect (and
            (oAt ?o1 ?p2)
            (not (holding ?r ?o1))
            (handempty ?r)
            (not (clear ?o2))
            (upon ?o1 ?o2)
        )
    )
    (:action PlaceOnObstacleWhenLeft
        :parameters (?r - robot ?o1 - obstacle ?o2 - obstacle ?p1 - pos ?p2 - pos)
        :precondition (and
            (dirIsLeft ?r)
            (rAt ?r ?p1)
            (oAt ?o2 ?p2)
            (holding ?r ?o1)
            (leftTo ?p2 ?p1)
            (clear ?o2)
            (isHeavy ?o2)
        )
        :effect (and
            (oAt ?o1 ?p2)
            (not (holding ?r ?o1))
            (handempty ?r)
            (not (clear ?o2))
            (upon ?o1 ?o2)
        )
    )
    (:action PlaceOnObstacleWhenRight
        :parameters (?r - robot ?o1 - obstacle ?o2 - obstacle ?p1 - pos ?p2 - pos)
        :precondition (and
            (dirIsRight ?r)
            (rAt ?r ?p1)
            (oAt ?o2 ?p2)
            (holding ?r ?o1)
            (rightTo ?p2 ?p1)
            (clear ?o2)
            (isHeavy ?o2)
        )
        :effect (and
            (oAt ?o1 ?p2)
            (not (holding ?r ?o1))
            (handempty ?r)
            (not (clear ?o2))
            (upon ?o1 ?o2)
        )
    )
)
