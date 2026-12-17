package com.metawebthree.event;

public class EventTypeMismatchException extends RuntimeException {

    public EventTypeMismatchException(Class<?> expected, Class<?> actual, EventType eventType) {
        super("Handler for " + eventType + " expected " + expected.getName()
            + " but received " + actual.getName());
    }
}
