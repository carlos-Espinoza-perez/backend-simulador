MODULE IRC5_TcpServer
    ! Servidor TCP para gemelo digital - compatible RobotWare 5 (requiere opcion 616-1 PC Interface)
    ! Bitacora: todo lo recibido, ejecutado y respondido se escribe en la ventana de operador (TPWrite)
    LOCAL VAR socketdev server_socket;
    LOCAL VAR socketdev client_socket;
    LOCAL VAR string client_ip;
    LOCAL VAR bool keep_listening := TRUE;
    LOCAL VAR bool client_bye := FALSE;
    LOCAL VAR num rx_count := 0;
    LOCAL VAR num last_errno := 0;
    LOCAL VAR string last_cmd := "NONE";
    LOCAL VAR string last_err_msg := "none";
    ! Senal para leer el estado de motores. En el IRC5 se configura como System Output "Motor On"
    ! (EIO > System Output). Si no existe, el modulo carga igual y se reporta "unknown".
    LOCAL VAR signaldo sig_motor_on;
    ! En RAPID los tipos signaldi/signaldo son non-value y deben declararse a nivel de MODULE
    LOCAL VAR signaldi sig_io_in;
    LOCAL VAR signaldo sig_io_out;
    ! 0 = sin intentar, 1 = senal enlazada, -1 = la senal no existe en el EIO
    LOCAL VAR num motor_alias := 0;
    CONST string MOTOR_ON_SIGNAL := "do_motor_on";

    CONST num SERVER_PORT := 5001;
    CONST num RECV_TIMEOUT := 30;
    ! TRUE: muestra en el FlexPendant cada trama, instruccion y respuesta (incluido PING)
    CONST bool LOG_TP := TRUE;

    PERS num cycle_counter := 0;
    PERS num current_speed := 100;

    CONST jointtarget JT_HOME := [[0,0,0,0,0,0],[9E+9,9E+9,9E+9,9E+9,9E+9,9E+9]];
    CONST jointtarget JT_DELTA_J1 := [[10,0,0,0,0,0],[9E+9,9E+9,9E+9,9E+9,9E+9,9E+9]];
    CONST jointtarget JT_SAFE_1 := [[0,15,-15,0,30,0],[9E+9,9E+9,9E+9,9E+9,9E+9,9E+9]];

    PROC main()
        TPErase;
        LogTP "=== IRC5_TcpServer (RW5) - bitacora activa ===";
        LogDiag "CFG";
        EnsureServer;
        WHILE keep_listening DO
            AcceptAndServe;
        ENDWHILE
    ENDPROC

    LOCAL PROC EnsureServer()
        IF SocketGetStatus(client_socket) <> SOCKET_CLOSED THEN
            SocketClose client_socket;
        ENDIF
        IF SocketGetStatus(server_socket) <> SOCKET_LISTENING THEN
            IF SocketGetStatus(server_socket) <> SOCKET_CLOSED THEN
                SocketClose server_socket;
            ENDIF
            SocketCreate server_socket;
            SocketBind server_socket, "0.0.0.0", SERVER_PORT;
            SocketListen server_socket;
            ErrWrite \I, "IRC5 TCP 5001", "Escuchando conexiones en 0.0.0.0:5001";
            LogTP "Servidor TCP activo en puerto 5001";
        ENDIF
    ENDPROC

    LOCAL PROC AcceptAndServe()
        EnsureServer;
        LogTP "Esperando cliente...";
        SocketAccept server_socket, client_socket \ClientAddress:=client_ip \Time:=WAIT_MAX;
        ErrWrite \I, "IRC5 TCP 5001", "Cliente conectado: " + client_ip;
        LogTP "Cliente conectado: " + client_ip;
        LogDiag "CFG";

        client_bye := FALSE;
        ClientLoop;

        IF SocketGetStatus(client_socket) <> SOCKET_CLOSED THEN
            SocketClose client_socket;
        ENDIF
        ErrWrite \I, "IRC5 TCP 5001", "Cliente desconectado, esperando nueva conexion";
        LogTP "Cliente desconectado";
    ERROR
        IF ERRNO = ERR_SOCK_TIMEOUT THEN
            RETRY;
        ELSE
            LogTP "ERROR socket servidor, errno " + NumToStr(ERRNO, 0) + ". Reiniciando";
            IF SocketGetStatus(client_socket) <> SOCKET_CLOSED THEN
                SocketClose client_socket;
            ENDIF
            IF SocketGetStatus(server_socket) <> SOCKET_CLOSED THEN
                SocketClose server_socket;
            ENDIF
            WaitTime 0.5;
            RETURN;
        ENDIF
    ENDPROC

    LOCAL PROC ClientLoop()
        VAR rawbytes rx_raw;
        VAR num n_bytes;
        VAR num len_hdr;
        VAR num len_body;
        VAR num p_params;
        VAR string hdr;
        VAR string body;

        WHILE NOT client_bye DO
            ClearRawBytes rx_raw;
            ! WAIT_MAX evita el warning 41581 (ERR_SOCK_TIMEOUT) cada 30s en el registro de eventos
            SocketReceive client_socket \RawData:=rx_raw \Time:=WAIT_MAX;
            n_bytes := RawBytesLen(rx_raw);

            IF n_bytes >= 2 THEN
                len_hdr := n_bytes;
                IF len_hdr > 80 THEN
                    len_hdr := 80;
                ENDIF
                UnpackRawBytes rx_raw, 1, hdr \ASCII:=len_hdr;

                body := hdr;
                IF StrLen(hdr) >= 8 THEN
                    ! En RAPID StrMatch retorna StrLen + 1 cuando no hay coincidencia
                    p_params := StrMatch(hdr, 1, """params""");
                    IF p_params <= StrLen(hdr) AND p_params <= n_bytes THEN
                        len_body := n_bytes - p_params + 1;
                        IF len_body > 80 THEN
                            len_body := 80;
                        ENDIF
                        UnpackRawBytes rx_raw, p_params, body \ASCII:=len_body;
                    ENDIF
                ENDIF

                rx_count := rx_count + 1;
                LogRx hdr, n_bytes;
                ProcessFrame rx_raw, n_bytes, hdr, body;
            ENDIF
        ENDWHILE
    ERROR
        IF ERRNO = ERR_SOCK_TIMEOUT THEN
            RETRY;
        ELSEIF ERRNO = ERR_SOCK_CLOSED THEN
            LogTP "La PC cerro la conexion sin DISCONNECT";
            RETURN;
        ELSE
            LogTP "ERROR en recepcion, errno " + NumToStr(ERRNO, 0);
            RETURN;
        ENDIF
    ENDPROC

    LOCAL PROC ProcessFrame(VAR rawbytes rx_raw, num n_bytes, string hdr, string body)
        VAR num msg_id := 0;
        VAR num p_id := 0;

        IF StrLen(hdr) < 10 THEN
            LogTP "  Trama descartada (muy corta)";
            RETURN;
        ENDIF

        p_id := StrMatch(hdr, 1, """id"":");
        IF p_id <= StrLen(hdr) THEN
            msg_id := ExtractNumber(hdr, p_id + 5);
        ENDIF

        IF NOT Contains(hdr, """cmd"":""") THEN
            SendError msg_id, "FORMATO_INVALIDO_FALTA_CMD";
            RETURN;
        ENDIF

        IF Contains(hdr, """cmd"":""PING""") THEN
            last_cmd := "PING";
            SocketSend client_socket \Str:=("{""id"":" + NumToStr(msg_id, 0) + ",""status"":""OK"",""data"":""PONG"",""error"":null}\0A");
            LogTx msg_id, "{""status"":""OK"",""data"":""PONG""}";

        ELSEIF Contains(hdr, """cmd"":""DISCONNECT""") THEN
            last_cmd := "DISCONNECT";
            SocketSend client_socket \Str:=("{""id"":" + NumToStr(msg_id, 0) + ",""status"":""OK"",""data"":""BYE"",""error"":null}\0A");
            LogTx msg_id, "{""status"":""OK"",""data"":""BYE""}";
            client_bye := TRUE;

        ELSEIF Contains(hdr, """cmd"":""STOP""") THEN
            last_cmd := "STOP";
            LogTP "EXE StopMove + ClearPath";
            StopMove \Quick;
            ClearPath;
            StartMove;
            SocketSend client_socket \Str:=("{""id"":" + NumToStr(msg_id, 0) + ",""status"":""OK"",""data"":""STOPPED"",""error"":null}\0A");
            LogTx msg_id, "{""status"":""OK"",""data"":""STOPPED""}";

        ELSEIF Contains(hdr, """cmd"":""GET_STATUS""") THEN
            HandleGetStatus msg_id;

        ELSEIF Contains(hdr, """cmd"":""GET_JOINTS""") THEN
            last_cmd := "GET_JOINTS";
            HandleGetJoints msg_id;

        ELSEIF Contains(hdr, """cmd"":""MOVE_JOINTS""") THEN
            last_cmd := "MOVE_JOINTS";
            HandleMoveJoints body, msg_id;

        ELSEIF Contains(hdr, """cmd"":""MOVE_PATH""") THEN
            last_cmd := "MOVE_PATH";
            HandleMovePath rx_raw, n_bytes, msg_id;

        ELSEIF Contains(hdr, """cmd"":""MOVE_PRESET""") THEN
            last_cmd := "MOVE_PRESET";
            HandleMovePreset body, msg_id;

        ELSEIF Contains(hdr, """cmd"":""GET_DI""") THEN
            HandleGetDI body, msg_id;

        ELSEIF Contains(hdr, """cmd"":""GET_DO""") THEN
            HandleGetDO body, msg_id;

        ELSEIF Contains(hdr, """cmd"":""SET_DO""") THEN
            HandleSetDO body, msg_id;

        ELSEIF Contains(hdr, """cmd"":""GET_VARIABLE""") THEN
            HandleGetVar body, msg_id;

        ELSE
            SendError msg_id, "COMANDO_NO_RECONOCIDO";
        ENDIF
    ENDPROC

    LOCAL PROC HandleGetStatus(num msg_id)
        VAR jointtarget jt_curr;
        VAR pos p_curr;
        VAR string op_mode := "auto";
        VAR string r_mode := "continuous";
        VAR string motors := "unknown";
        VAR num ovr := 100;

        op_mode := OpModeTxt();
        IF RunMode() <> RUN_CONT_CYCLE THEN
            r_mode := "step";
        ENDIF
        ovr := CSpeedOverride();
        motors := MotorState();
        jt_curr := CJointT();
        p_curr := CPos(\Tool:=tool0);

        SocketSend client_socket \Str:=("{""id"":" + NumToStr(msg_id, 0) + ",""status"":""OK"",");
        SocketSend client_socket \Str:=("""data"":{""exec_state"":""running"",""mode"":""" + op_mode + """,""run_mode"":""" + r_mode + """,");
        SocketSend client_socket \Str:=("""motors"":""" + motors + """,""speed_override"":" + NumToStr(ovr, 0) + ",");
        SocketSend client_socket \Str:=("""cycle_counter"":" + NumToStr(cycle_counter, 0) + ",""rx_count"":" + NumToStr(rx_count, 0) + ",");
        SocketSend client_socket \Str:=("""last_cmd"":""" + last_cmd + """,""last_errno"":" + NumToStr(last_errno, 0) + ",");
        SocketSend client_socket \Str:=("""last_error"":""" + last_err_msg + """,""controller"":""IRC5_RW5"",");
        SocketSend client_socket \Str:=("""tcp_mm"":[" + NumToStr(p_curr.x, 1) + "," + NumToStr(p_curr.y, 1) + "," + NumToStr(p_curr.z, 1) + "],");
        SocketSend client_socket \Str:=("""joints"":[" + NumToStr(jt_curr.robax.rax_1, 2) + "," + NumToStr(jt_curr.robax.rax_2, 2) + "," + NumToStr(jt_curr.robax.rax_3, 2) + ",");
        SocketSend client_socket \Str:=(NumToStr(jt_curr.robax.rax_4, 2) + "," + NumToStr(jt_curr.robax.rax_5, 2) + "," + NumToStr(jt_curr.robax.rax_6, 2) + "]},""error"":null}\0A");
        LogTx msg_id, "OK STATUS " + op_mode + " mot=" + motors + " vel=" + NumToStr(ovr, 0) + "% " + r_mode;
        LogJoints "TX#" + NumToStr(msg_id, 0) + " q=", jt_curr;
    ERROR
        SendError msg_id, "ERROR_LECTURA_ESTADO";
        RETURN;
    ENDPROC

    LOCAL FUNC string OpModeTxt()
        IF OpMode() = OP_MAN_PROG THEN
            RETURN "manual_T1";
        ELSEIF OpMode() = OP_MAN_TEST THEN
            RETURN "manual_T2";
        ELSEIF OpMode() = OP_AUTO THEN
            RETURN "auto";
        ENDIF
        RETURN "other";
    ENDFUNC

    ! Lee la System Output "Motor On" si esta configurada; si no existe responde "unknown"
    ! sin detener el programa (AliasIO falla y lo atrapa el manejador de errores).
    LOCAL FUNC string MotorState()
        IF motor_alias = 0 THEN
            motor_alias := -1;
            AliasIO MOTOR_ON_SIGNAL, sig_motor_on;
            motor_alias := 1;
        ENDIF
        IF motor_alias < 0 THEN
            RETURN "unknown";
        ENDIF
        IF DOutput(sig_motor_on) = 1 THEN
            RETURN "on";
        ENDIF
        RETURN "off";
    ERROR
        RETURN "unknown";
    ENDFUNC

    LOCAL PROC HandleGetJoints(num msg_id)
        VAR jointtarget jt_curr;
        jt_curr := CJointT();

        SocketSend client_socket \Str:=("{""id"":" + NumToStr(msg_id, 0) + ",""status"":""OK"",""data"":{""joints"":[");
        SocketSend client_socket \Str:=(NumToStr(jt_curr.robax.rax_1, 2) + "," + NumToStr(jt_curr.robax.rax_2, 2) + "," + NumToStr(jt_curr.robax.rax_3, 2) + ",");
        SocketSend client_socket \Str:=(NumToStr(jt_curr.robax.rax_4, 2) + "," + NumToStr(jt_curr.robax.rax_5, 2) + "," + NumToStr(jt_curr.robax.rax_6, 2) + "]},""error"":null}\0A");
        LogJoints "TX#" + NumToStr(msg_id, 0) + " OK ", jt_curr;
    ERROR
        SendError msg_id, "ERROR_LECTURA_ARTICULACIONES";
        RETURN;
    ENDPROC

    LOCAL PROC HandleMoveJoints(string body, num msg_id)
        VAR num p_curr := 0;
        VAR num p_spd := 0;
        VAR num spd_val := 100;
        VAR string spd_name := "v100";
        VAR num q1 := 0;
        VAR num q2 := 0;
        VAR num q3 := 0;
        VAR num q4 := 0;
        VAR num q5 := 0;
        VAR num q6 := 0;
        VAR speeddata spd;
        VAR jointtarget target_jt;

        IF StrLen(body) < 12 THEN
            SendError msg_id, "PARAMETRO_JOINTS_FALTANTE";
            RETURN;
        ENDIF

        p_curr := StrMatch(body, 1, "[");
        IF p_curr >= StrLen(body) THEN
            SendError msg_id, "PARAMETRO_JOINTS_FALTANTE";
            RETURN;
        ENDIF

        p_curr := p_curr + 1;
        q1 := ExtractFloat(body, p_curr);

        p_curr := NextComma(body, p_curr);
        IF p_curr = 0 THEN SendError msg_id, "ERROR_PARSE_Q2"; RETURN; ENDIF
        q2 := ExtractFloat(body, p_curr);

        p_curr := NextComma(body, p_curr);
        IF p_curr = 0 THEN SendError msg_id, "ERROR_PARSE_Q3"; RETURN; ENDIF
        q3 := ExtractFloat(body, p_curr);

        p_curr := NextComma(body, p_curr);
        IF p_curr = 0 THEN SendError msg_id, "ERROR_PARSE_Q4"; RETURN; ENDIF
        q4 := ExtractFloat(body, p_curr);

        p_curr := NextComma(body, p_curr);
        IF p_curr = 0 THEN SendError msg_id, "ERROR_PARSE_Q5"; RETURN; ENDIF
        q5 := ExtractFloat(body, p_curr);

        p_curr := NextComma(body, p_curr);
        IF p_curr = 0 THEN SendError msg_id, "ERROR_PARSE_Q6"; RETURN; ENDIF
        q6 := ExtractFloat(body, p_curr);

        IF q1 < -180 OR q1 > 180 OR q2 < -90 OR q2 > 110 OR q3 < -230 OR q3 > 50 OR q4 < -200 OR q4 > 200 OR q5 < -115 OR q5 > 115 OR q6 < -400 OR q6 > 400 THEN
            SendError msg_id, "LIMITES_ARTICULARES_EXCEDIDOS";
            RETURN;
        ENDIF

        ! Si "speed" no llega completo (trama recortada a 80 caracteres) se usa v50, la mas lenta
        spd := v50;
        spd_name := "v50";
        p_spd := StrMatch(body, 1, """speed"":");
        IF p_spd <= StrLen(body) THEN
            spd_val := ExtractFloat(body, p_spd + 8);
            IF spd_val <= 50 THEN
                spd := v50;
                spd_name := "v50";
            ELSEIF spd_val <= 100 THEN
                spd := v100;
                spd_name := "v100";
            ELSEIF spd_val <= 200 THEN
                spd := v200;
                spd_name := "v200";
            ELSEIF spd_val <= 500 THEN
                spd := v500;
                spd_name := "v500";
            ELSE
                spd := v1000;
                spd_name := "v1000";
            ENDIF
        ENDIF

        target_jt := [[q1, q2, q3, q4, q5, q6], [9E+9, 9E+9, 9E+9, 9E+9, 9E+9, 9E+9]];
        LogJoints "EXE MoveAbsJ " + spd_name + " ", target_jt;
        ! fine: la respuesta COMPLETED se envia cuando el robot realmente llego al punto
        MoveAbsJ target_jt, spd, fine, tool0;
        cycle_counter := cycle_counter + 1;

        SocketSend client_socket \Str:=("{""id"":" + NumToStr(msg_id, 0) + ",""status"":""OK"",");
        SocketSend client_socket \Str:=("""data"":{""state"":""COMPLETED"",""joints"":[");
        SocketSend client_socket \Str:=(NumToStr(q1, 2) + "," + NumToStr(q2, 2) + "," + NumToStr(q3, 2) + ",");
        SocketSend client_socket \Str:=(NumToStr(q4, 2) + "," + NumToStr(q5, 2) + "," + NumToStr(q6, 2) + "]},""error"":null}\0A");
        LogTx msg_id, "OK COMPLETED ciclo=" + NumToStr(cycle_counter, 0);
    ERROR
        last_errno := ERRNO;
        last_err_msg := "MOVE_JOINTS_ERRNO_" + NumToStr(last_errno, 0);
        LogTP "ERR MoveAbsJ errno=" + NumToStr(last_errno, 0);
        LogDiag "ERR";
        SendError msg_id, "FALLO_EJECUCION_MOVIMIENTO";
        RETURN;
    ENDPROC

    LOCAL FUNC speeddata ParseSpeed(string s, INOUT string spd_name)
        VAR num p_spd := 0;
        VAR num spd_val := 50;

        spd_name := "v50";
        p_spd := StrMatch(s, 1, """speed"":");
        IF p_spd <= StrLen(s) THEN
            spd_val := ExtractFloat(s, p_spd + 8);
            IF spd_val <= 50 THEN
                spd_name := "v50";
                RETURN v50;
            ELSEIF spd_val <= 100 THEN
                spd_name := "v100";
                RETURN v100;
            ELSEIF spd_val <= 200 THEN
                spd_name := "v200";
                RETURN v200;
            ELSEIF spd_val <= 500 THEN
                spd_name := "v500";
                RETURN v500;
            ELSE
                spd_name := "v1000";
                RETURN v1000;
            ENDIF
        ENDIF
        RETURN v50;
    ENDFUNC

    LOCAL FUNC zonedata ParseZone(string s, INOUT string zn_name)
        IF Contains(s, """zone"":""fine""") THEN
            zn_name := "fine";
            RETURN fine;
        ELSEIF Contains(s, """zone"":""z0""") THEN
            zn_name := "z0";
            RETURN z0;
        ELSEIF Contains(s, """zone"":""z1""") THEN
            zn_name := "z1";
            RETURN z1;
        ELSEIF Contains(s, """zone"":""z5""") THEN
            zn_name := "z5";
            RETURN z5;
        ELSEIF Contains(s, """zone"":""z20""") THEN
            zn_name := "z20";
            RETURN z20;
        ELSEIF Contains(s, """zone"":""z50""") THEN
            zn_name := "z50";
            RETURN z50;
        ELSEIF Contains(s, """zone"":""z100""") THEN
            zn_name := "z100";
            RETURN z100;
        ENDIF
        zn_name := "z10";
        RETURN z10;
    ENDFUNC

    ! Lee "points" en ventanas de 80 bytes desde rx_raw para enlazar MoveAbsJ con zona
    LOCAL PROC HandleMovePath(VAR rawbytes rx_raw, num n_bytes, num msg_id)
        VAR jointtarget pts{30};
        VAR num n_pts := 0;
        VAR speeddata spd;
        VAR zonedata zn;
        VAR string spd_name := "v50";
        VAR string zn_name := "z10";
        VAR string hdr_raw := "";
        VAR string win := "";
        VAR num p_params := 0;
        VAR num p_pts := 0;
        VAR num pos := 1;
        VAR num len_w := 0;
        VAR num p_open := 0;
        VAR num p_close := 0;
        VAR num p_curr := 0;
        VAR num q1 := 0;
        VAR num q2 := 0;
        VAR num q3 := 0;
        VAR num q4 := 0;
        VAR num q5 := 0;
        VAR num q6 := 0;
        VAR num i := 0;

        len_w := n_bytes;
        IF len_w > 80 THEN len_w := 80; ENDIF
        UnpackRawBytes rx_raw, 1, hdr_raw \ASCII:=len_w;
        p_params := StrMatch(hdr_raw, 1, """params""");
        IF p_params > StrLen(hdr_raw) OR p_params > n_bytes THEN
            SendError msg_id, "PARAMETROS_FALTANTES";
            RETURN;
        ENDIF

        len_w := n_bytes - p_params + 1;
        IF len_w > 80 THEN len_w := 80; ENDIF
        UnpackRawBytes rx_raw, p_params, win \ASCII:=len_w;

        spd := ParseSpeed(win, spd_name);
        zn := ParseZone(win, zn_name);
        p_pts := StrMatch(win, 1, """points"":[");
        IF p_pts > StrLen(win) THEN
            SendError msg_id, "PARAMETRO_POINTS_FALTANTE";
            RETURN;
        ENDIF

        pos := p_params + p_pts + 9;
        WHILE pos <= n_bytes AND n_pts < 30 DO
            len_w := n_bytes - pos + 1;
            IF len_w > 80 THEN len_w := 80; ENDIF
            IF len_w < 1 THEN
                pos := n_bytes + 1;
            ELSE
                UnpackRawBytes rx_raw, pos, win \ASCII:=len_w;
                IF StrPart(win, 1, 1) = "]" THEN
                    pos := n_bytes + 1;
                ELSE
                    p_open := StrMatch(win, 1, "[");
                    IF p_open > StrLen(win) THEN
                        pos := n_bytes + 1;
                    ELSE
                        pos := pos + p_open;
                        len_w := n_bytes - pos + 1;
                        IF len_w > 80 THEN len_w := 80; ENDIF
                        IF len_w < 11 THEN
                            SendError msg_id, "ERROR_PARSE_PATH";
                            RETURN;
                        ENDIF
                        UnpackRawBytes rx_raw, pos, win \ASCII:=len_w;
                        p_close := StrMatch(win, 1, "]");
                        IF p_close > StrLen(win) THEN
                            SendError msg_id, "ERROR_PARSE_PATH";
                            RETURN;
                        ENDIF

                        p_curr := 1;
                        q1 := ExtractFloat(win, p_curr);
                        p_curr := NextComma(win, p_curr);
                        IF p_curr = 0 THEN SendError msg_id, "ERROR_PARSE_Q2"; RETURN; ENDIF
                        q2 := ExtractFloat(win, p_curr);
                        p_curr := NextComma(win, p_curr);
                        IF p_curr = 0 THEN SendError msg_id, "ERROR_PARSE_Q3"; RETURN; ENDIF
                        q3 := ExtractFloat(win, p_curr);
                        p_curr := NextComma(win, p_curr);
                        IF p_curr = 0 THEN SendError msg_id, "ERROR_PARSE_Q4"; RETURN; ENDIF
                        q4 := ExtractFloat(win, p_curr);
                        p_curr := NextComma(win, p_curr);
                        IF p_curr = 0 THEN SendError msg_id, "ERROR_PARSE_Q5"; RETURN; ENDIF
                        q5 := ExtractFloat(win, p_curr);
                        p_curr := NextComma(win, p_curr);
                        IF p_curr = 0 THEN SendError msg_id, "ERROR_PARSE_Q6"; RETURN; ENDIF
                        q6 := ExtractFloat(win, p_curr);

                        IF q1 < -180 OR q1 > 180 OR q2 < -90 OR q2 > 110 OR q3 < -230 OR q3 > 50 OR q4 < -200 OR q4 > 200 OR q5 < -115 OR q5 > 115 OR q6 < -400 OR q6 > 400 THEN
                            SendError msg_id, "LIMITES_ARTICULARES_EXCEDIDOS";
                            RETURN;
                        ENDIF

                        n_pts := n_pts + 1;
                        pts{n_pts} := [[q1, q2, q3, q4, q5, q6], [9E+9, 9E+9, 9E+9, 9E+9, 9E+9, 9E+9]];
                        pos := pos + p_close;
                    ENDIF
                ENDIF
            ENDIF
        ENDWHILE

        IF n_pts = 0 THEN
            SendError msg_id, "PATH_VACIO";
            RETURN;
        ENDIF

        LogTP "EXE MovePath " + NumToStr(n_pts, 0) + " pts " + spd_name + " " + zn_name;
        FOR i FROM 1 TO n_pts DO
            IF i < n_pts THEN
                MoveAbsJ pts{i}, spd, zn, tool0;
            ELSE
                MoveAbsJ pts{i}, spd, fine, tool0;
            ENDIF
        ENDFOR
        cycle_counter := cycle_counter + 1;

        SocketSend client_socket \Str:=("{""id"":" + NumToStr(msg_id, 0) + ",""status"":""OK"",");
        SocketSend client_socket \Str:=("""data"":{""state"":""COMPLETED"",""count"":" + NumToStr(n_pts, 0) + ",");
        SocketSend client_socket \Str:=("""joints"":[" + NumToStr(q1, 2) + "," + NumToStr(q2, 2) + "," + NumToStr(q3, 2) + ",");
        SocketSend client_socket \Str:=(NumToStr(q4, 2) + "," + NumToStr(q5, 2) + "," + NumToStr(q6, 2) + "]},""error"":null}\0A");
        LogTx msg_id, "OK PATH pts=" + NumToStr(n_pts, 0);
    ERROR
        last_errno := ERRNO;
        last_err_msg := "MOVE_PATH_ERRNO_" + NumToStr(last_errno, 0);
        LogTP "ERR MovePath errno=" + NumToStr(last_errno, 0);
        LogDiag "ERR";
        SendError msg_id, "FALLO_EJECUCION_PATH";
        RETURN;
    ENDPROC

    LOCAL PROC HandleMovePreset(string body, num msg_id)
        VAR jointtarget target_jt;
        VAR string preset_name := "";

        IF Contains(body, """HOME""") THEN
            target_jt := JT_HOME;
            preset_name := "HOME";
        ELSEIF Contains(body, """TEST_DELTA_J1""") THEN
            target_jt := JT_DELTA_J1;
            preset_name := "TEST_DELTA_J1";
        ELSEIF Contains(body, """TEST_SAFE_1""") THEN
            target_jt := JT_SAFE_1;
            preset_name := "TEST_SAFE_1";
        ELSE
            SendError msg_id, "PRESET_NO_AUTORIZADO";
            RETURN;
        ENDIF

        LogJoints "EXE Preset " + preset_name + " v100 ", target_jt;
        MoveAbsJ target_jt, v100, fine, tool0;
        cycle_counter := cycle_counter + 1;

        SocketSend client_socket \Str:=("{""id"":" + NumToStr(msg_id, 0) + ",""status"":""OK"",");
        SocketSend client_socket \Str:=("""data"":{""state"":""COMPLETED"",""target"":""" + preset_name + """},""error"":null}\0A");
        LogTx msg_id, "OK COMPLETED " + preset_name;
    ERROR
        last_errno := ERRNO;
        last_err_msg := "MOVE_PRESET_ERRNO_" + NumToStr(last_errno, 0);
        LogTP "ERR Preset errno=" + NumToStr(last_errno, 0);
        LogDiag "ERR";
        SendError msg_id, "FALLO_EJECUCION_PRESET";
        RETURN;
    ENDPROC

    ! E/S digitales reales del controlador (EIO) mediante AliasIO + DInput/DOutput/SetDO
    LOCAL PROC HandleGetDI(string body, num msg_id)
        VAR string sig_name := "";
        VAR dionum val := 0;

        sig_name := ExtractJsonStr(body, "name");
        IF sig_name = "" THEN
            SendError msg_id, "NOMBRE_SENAL_FALTANTE";
            RETURN;
        ENDIF

        AliasIO sig_name, sig_io_in;
        val := DInput(sig_io_in);
        SocketSend client_socket \Str:=("{""id"":" + NumToStr(msg_id, 0) + ",""status"":""OK"",""data"":" + NumToStr(val, 0) + ",""error"":null}\0A");
        LogTx msg_id, "OK DI " + sig_name + "=" + NumToStr(val, 0);
    ERROR
        SendError msg_id, "SENAL_DI_NO_CONFIGURADA";
        RETURN;
    ENDPROC

    LOCAL PROC HandleGetDO(string body, num msg_id)
        VAR string sig_name := "";
        VAR dionum val := 0;

        sig_name := ExtractJsonStr(body, "name");
        IF sig_name = "" THEN
            SendError msg_id, "NOMBRE_SENAL_FALTANTE";
            RETURN;
        ENDIF

        AliasIO sig_name, sig_io_out;
        val := DOutput(sig_io_out);
        SocketSend client_socket \Str:=("{""id"":" + NumToStr(msg_id, 0) + ",""status"":""OK"",""data"":" + NumToStr(val, 0) + ",""error"":null}\0A");
        LogTx msg_id, "OK DO " + sig_name + "=" + NumToStr(val, 0);
    ERROR
        SendError msg_id, "SENAL_DO_NO_CONFIGURADA";
        RETURN;
    ENDPROC

    LOCAL PROC HandleSetDO(string body, num msg_id)
        VAR string sig_name := "";
        VAR dionum val := 0;

        sig_name := ExtractJsonStr(body, "name");
        IF sig_name = "" THEN
            SendError msg_id, "NOMBRE_SENAL_FALTANTE";
            RETURN;
        ENDIF

        IF Contains(body, """value"":1") THEN
            val := 1;
        ELSEIF Contains(body, """value"":0") THEN
            val := 0;
        ELSE
            SendError msg_id, "VALOR_DIGITAL_INVALIDO";
            RETURN;
        ENDIF

        AliasIO sig_name, sig_io_out;
        SetDO sig_io_out, val;
        SocketSend client_socket \Str:=("{""id"":" + NumToStr(msg_id, 0) + ",""status"":""OK"",""data"":" + NumToStr(val, 0) + ",""error"":null}\0A");
        LogTx msg_id, "OK SET_DO " + sig_name + "=" + NumToStr(val, 0);
    ERROR
        last_errno := ERRNO;
        last_err_msg := "SET_DO_" + NumToStr(last_errno, 0);
        SendError msg_id, "SALIDA_NO_CONFIGURADA";
        RETURN;
    ENDPROC

    LOCAL PROC HandleGetVar(string body, num msg_id)
        VAR num ovr := 100;

        IF Contains(body, "cycle_counter") OR Contains(body, "cycle_count") THEN
            SocketSend client_socket \Str:=("{""id"":" + NumToStr(msg_id, 0) + ",""status"":""OK"",""data"":" + NumToStr(cycle_counter, 0) + ",""error"":null}\0A");
            LogTx msg_id, "OK cycle_counter=" + NumToStr(cycle_counter, 0);
        ELSEIF Contains(body, "speed_override") THEN
            ovr := CSpeedOverride();
            SocketSend client_socket \Str:=("{""id"":" + NumToStr(msg_id, 0) + ",""status"":""OK"",""data"":" + NumToStr(ovr, 0) + ",""error"":null}\0A");
            LogTx msg_id, "OK speed_override=" + NumToStr(ovr, 0);
        ELSEIF Contains(body, "current_speed") THEN
            SocketSend client_socket \Str:=("{""id"":" + NumToStr(msg_id, 0) + ",""status"":""OK"",""data"":" + NumToStr(current_speed, 0) + ",""error"":null}\0A");
            LogTx msg_id, "OK current_speed=" + NumToStr(current_speed, 0);
        ELSE
            SendError msg_id, "VARIABLE_NO_ENCONTRADA";
        ENDIF
    ENDPROC

    LOCAL PROC SendError(num msg_id, string err_desc)
        SocketSend client_socket \Str:=("{""id"":" + NumToStr(msg_id, 0) + ",""status"":""ERROR"",""data"":null,");
        SocketSend client_socket \Str:=("""error"":""" + err_desc + """}\0A");
        LogTx msg_id, "ERROR " + err_desc;
    ENDPROC

    ! ---------------- Bitacora (FlexPendant + Salida RobotStudio) ----------------

    LOCAL PROC LogTP(string s)
        VAR string msg;
        VAR string hdr;

        IF NOT LOG_TP RETURN;
        msg := s;
        IF StrLen(msg) > 80 THEN
            msg := StrPart(msg, 1, 80);
        ENDIF
        hdr := msg;
        IF StrLen(hdr) > 40 THEN
            hdr := StrPart(hdr, 1, 40);
        ENDIF
        TPWrite msg;
        ErrWrite \I, hdr, msg;
    ENDPROC

    LOCAL PROC LogTx(num msg_id, string body_txt)
        VAR string prefix;
        VAR string clean;
        VAR num room;

        IF NOT LOG_TP RETURN;
        prefix := "TX#" + NumToStr(msg_id, 0) + " ";
        clean := body_txt;
        room := 80 - StrLen(prefix);
        IF StrLen(clean) > room THEN
            clean := StrPart(clean, 1, room);
        ENDIF
        LogTP prefix + clean;
    ENDPROC

    ! Registra modo de operacion (auto/T1/T2), motores, velocidad % del FlexPendant y modo de ciclo
    LOCAL PROC LogDiag(string tag)
        VAR string r := "cont";
        VAR num ovr := 100;

        IF NOT LOG_TP RETURN;
        IF RunMode() <> RUN_CONT_CYCLE THEN
            r := "paso";
        ENDIF
        ovr := CSpeedOverride();
        LogTP tag + " " + OpModeTxt() + " mot=" + MotorState() + " vel=" + NumToStr(ovr, 0) + "% " + r;
    ENDPROC

    ! Muestra la trama cruda recibida: "RX#12 {"id":12,"cmd":"PING","params":{}}"
    ! Concatenar mas de 80 caracteres en RAPID da error, por eso se recorta ANTES de unir
    LOCAL PROC LogRx(string hdr, num n_bytes)
        VAR string prefix;
        VAR string clean;
        VAR num room;

        IF NOT LOG_TP RETURN;
        prefix := "RX#" + NumToStr(rx_count, 0) + " ";
        clean := CleanLine(hdr);
        room := 80 - StrLen(prefix);
        IF StrLen(clean) > room THEN
            clean := StrPart(clean, 1, room);
        ENDIF
        LogTP prefix + clean;
        IF n_bytes > 80 THEN
            LogTP "  (trama de " + NumToStr(n_bytes, 0) + " bytes, se muestran 80)";
        ENDIF
    ENDPROC

    LOCAL PROC LogJoints(string prefix, jointtarget jt)
        VAR string s;

        IF NOT LOG_TP RETURN;
        s := "[" + NumToStr(jt.robax.rax_1, 1) + "," + NumToStr(jt.robax.rax_2, 1) + "," + NumToStr(jt.robax.rax_3, 1);
        s := s + "," + NumToStr(jt.robax.rax_4, 1) + "," + NumToStr(jt.robax.rax_5, 1) + "," + NumToStr(jt.robax.rax_6, 1) + "]";
        IF StrLen(prefix) + StrLen(s) > 80 THEN
            LogTP prefix;
            LogTP "  " + s;
        ELSE
            LogTP prefix + s;
        ENDIF
    ENDPROC

    ! Quita el salto de linea final (\0A / \0D) para que se vea limpio en pantalla
    LOCAL FUNC string CleanLine(string s)
        VAR string r;
        VAR num p;

        r := s;
        p := StrMatch(r, 1, "\0A");
        IF p <= StrLen(r) THEN
            IF p > 1 THEN
                r := StrPart(r, 1, p - 1);
            ELSE
                r := "";
            ENDIF
        ENDIF
        p := StrMatch(r, 1, "\0D");
        IF p <= StrLen(r) THEN
            IF p > 1 THEN
                r := StrPart(r, 1, p - 1);
            ELSE
                r := "";
            ENDIF
        ENDIF
        RETURN r;
    ENDFUNC

    ! ---------------- Utilidades de parseo ----------------

    LOCAL FUNC bool Contains(string s, string pat)
        IF StrLen(s) = 0 OR StrLen(pat) = 0 OR StrLen(pat) > StrLen(s) THEN
            RETURN FALSE;
        ENDIF
        RETURN StrMatch(s, 1, pat) <= StrLen(s);
    ENDFUNC

    ! Extrae el valor string de un campo JSON tipo "key":"valor"
    LOCAL FUNC string ExtractJsonStr(string s, string key)
        VAR string pat;
        VAR string res := "";
        VAR string c := "";
        VAR num p := 0;
        VAR num i := 0;

        pat := """" + key + """:""";
        p := StrMatch(s, 1, pat);
        IF p > StrLen(s) THEN
            RETURN "";
        ENDIF

        i := p + StrLen(pat);
        WHILE i <= StrLen(s) DO
            c := StrPart(s, i, 1);
            IF c = """" THEN
                i := StrLen(s) + 1;
            ELSE
                res := res + c;
            ENDIF
            i := i + 1;
        ENDWHILE
        RETURN res;
    ENDFUNC

    LOCAL FUNC num NextComma(string s, num idx)
        VAR num p;
        IF idx < 1 OR idx > StrLen(s) THEN
            RETURN 0;
        ENDIF
        p := StrMatch(s, idx, ",");
        IF p >= StrLen(s) THEN
            RETURN 0;
        ENDIF
        RETURN p + 1;
    ENDFUNC

    LOCAL FUNC num ExtractNumber(string s, num start_idx)
        VAR string digit_str := "";
        VAR string c := "";
        VAR num i;
        VAR num val := 0;
        VAR bool ok := FALSE;

        IF start_idx < 1 OR start_idx > StrLen(s) THEN
            RETURN 0;
        ENDIF

        i := start_idx;
        WHILE i <= StrLen(s) DO
            c := StrPart(s, i, 1);
            ! StrFind retorna 1..10 si el digito pertenece al conjunto y 11 si no pertenece
            IF StrFind("0123456789", 1, c) <= 10 THEN
                digit_str := digit_str + c;
            ELSEIF StrLen(digit_str) > 0 THEN
                i := StrLen(s) + 1;
            ENDIF
            i := i + 1;
        ENDWHILE

        IF StrLen(digit_str) > 0 THEN
            ok := StrToVal(digit_str, val);
        ENDIF
        RETURN val;
    ENDFUNC

    LOCAL FUNC num ExtractFloat(string s, num start_idx)
        VAR string num_str := "";
        VAR string c := "";
        VAR num i;
        VAR num val := 0;
        VAR bool ok := FALSE;

        IF start_idx < 1 OR start_idx > StrLen(s) THEN
            RETURN 0;
        ENDIF

        i := start_idx;
        WHILE i <= StrLen(s) DO
            c := StrPart(s, i, 1);
            IF c = "-" OR c = "." OR StrFind("0123456789", 1, c) <= 10 THEN
                num_str := num_str + c;
            ELSEIF StrLen(num_str) > 0 THEN
                i := StrLen(s) + 1;
            ENDIF
            i := i + 1;
        ENDWHILE

        IF StrLen(num_str) > 0 THEN
            ok := StrToVal(num_str, val);
        ENDIF
        RETURN val;
    ENDFUNC

ENDMODULE
