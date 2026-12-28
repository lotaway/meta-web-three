package com.metawebthree.mes.application.scada;

public class CommandAcknowledgementConflictException extends RuntimeException {
    public CommandAcknowledgementConflictException(String message) {
        super(message);
    }
}
