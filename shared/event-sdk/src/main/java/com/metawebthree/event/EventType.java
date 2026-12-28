package com.metawebthree.event;

import com.metawebthree.event.domain.InventoryReleasedEvent;
import com.metawebthree.event.domain.PaymentCompletedEvent;
import com.metawebthree.event.domain.ShipmentCreatedEvent;
import com.metawebthree.event.domain.InvoiceCreatedEvent;
import com.metawebthree.event.domain.LogisticsCreatedEvent;
import com.metawebthree.event.domain.LogisticsTrackingUpdatedEvent;
import com.metawebthree.event.domain.LogisticsDispatchedEvent;
import com.metawebthree.event.domain.LogisticsDeliveredEvent;
import com.metawebthree.event.domain.MesTaskCompletedEvent;
import com.metawebthree.event.domain.MesWorkOrderCompletedEvent;
import com.metawebthree.event.domain.InvoiceIssuedEvent;
import com.metawebthree.event.domain.InvoiceVoidedEvent;
import com.metawebthree.event.domain.InvoiceRedFlushedEvent;
import com.metawebthree.event.domain.SettlementCreatedEvent;
import com.metawebthree.event.domain.SettlementCompletedEvent;
import com.metawebthree.event.domain.SettlementFailedEvent;
import com.metawebthree.event.domain.ReconciliationCompletedEvent;

public enum EventType {

    ORDER_CREATED("order.created", OrderCreatedEvent.class),
    ORDER_UPDATED("order.updated"),
    ORDER_CANCELLED("order.cancelled"),
    ORDER_COMPLETED("order.completed"),

    INVENTORY_RESERVED("inventory.reserved", InventoryReservedEvent.class),
    INVENTORY_RELEASED("inventory.released", InventoryReleasedEvent.class),
    INVENTORY_ADJUSTED("inventory.adjusted"),
    INVENTORY_LOW_STOCK("inventory.low_stock"),

    PAYMENT_INITIATED("payment.initiated"),
    PAYMENT_COMPLETED("payment.completed", PaymentCompletedEvent.class),
    PAYMENT_FAILED("payment.failed"),
    PAYMENT_REFUNDED("payment.refunded"),

    SHIPMENT_CREATED("shipment.created", ShipmentCreatedEvent.class),
    SHIPMENT_DISPATCHED("shipment.dispatched"),
    SHIPMENT_DELIVERED("shipment.delivered"),

    USER_REGISTERED("user.registered"),
    USER_UPDATED("user.updated"),

    CART_ITEM_ADDED("cart.item_added"),
    CART_ITEM_REMOVED("cart.item_removed"),
    CART_CLEARED("cart.cleared"),

    ACCOUNT_CREATED("finance.account_created"),
    ACCOUNT_FROZEN("finance.account_frozen"),
    ACCOUNT_UNFROZEN("finance.account_unfrozen"),
    ACCOUNT_CLOSED("finance.account_closed"),
    ACCOUNT_BALANCE_CHANGED("finance.account_balance_changed"),
    VOUCHER_CREATED("finance.voucher_created"),
    VOUCHER_POSTED("finance.voucher_posted"),
    VOUCHER_REVERSED("finance.voucher_reversed"),

    SETTLEMENT_CREATED("settlement.created", SettlementCreatedEvent.class),
    SETTLEMENT_CONFIRMED("settlement.confirmed"),
    SETTLEMENT_COMPLETED("settlement.completed", SettlementCompletedEvent.class),
    SETTLEMENT_FAILED("settlement.failed", SettlementFailedEvent.class),
    SETTLEMENT_CANCELLED("settlement.cancelled"),
    RECONCILIATION_COMPLETED("settlement.reconciliation_completed", ReconciliationCompletedEvent.class),

    INVOICE_CREATED("invoice.created", InvoiceCreatedEvent.class),
    INVOICE_ISSUED("invoice.issued", InvoiceIssuedEvent.class),
    INVOICE_VOIDED("invoice.voided", InvoiceVoidedEvent.class),
    INVOICE_RED_FLUSHED("invoice.red_flushed", InvoiceRedFlushedEvent.class),

    SALES_REPORT_GENERATED("reporting.sales_report_generated"),
    INVENTORY_REPORT_GENERATED("reporting.inventory_report_generated"),
    FINANCIAL_REPORT_GENERATED("reporting.financial_report_generated"),

    PROCUREMENT_CREATED("procurement.created"),
    PROCUREMENT_APPROVED("procurement.approved"),
    PROCUREMENT_REJECTED("procurement.rejected"),
    PROCUREMENT_COMPLETED("procurement.completed"),
    PROCUREMENT_CANCELLED("procurement.cancelled"),

    SUPPLIER_CREATED("supplier.created"),
    SUPPLIER_UPDATED("supplier.updated"),
    SUPPLIER_ASSESSMENT_CHANGED("supplier.assessment_changed"),
    SUPPLIER_STATUS_CHANGED("supplier.status_changed"),

    WAREHOUSE_CREATED("warehouse.created"),
    WAREHOUSE_STOCK_IN("warehouse.stock_in"),
    WAREHOUSE_STOCK_OUT("warehouse.stock_out"),
    WAREHOUSE_TRANSFER("warehouse.transfer"),
    INBOUND_ORDER_CREATED("warehouse.inbound_created"),
    INBOUND_ORDER_COMPLETED("warehouse.inbound_completed"),

    LOGISTICS_CREATED("logistics.created", LogisticsCreatedEvent.class),
    LOGISTICS_TRACKING_UPDATED("logistics.tracking_updated", LogisticsTrackingUpdatedEvent.class),
    LOGISTICS_DISPATCHED("logistics.dispatched", LogisticsDispatchedEvent.class),
    LOGISTICS_DELIVERED("logistics.delivered", LogisticsDeliveredEvent.class),

    PRODUCTION_ORDER_RELEASED("production.order_released"),
    MES_WORK_ORDER_COMPLETED("mes.work_order_completed", MesWorkOrderCompletedEvent.class),
    MES_WORK_ORDER_STARTED("mes.work_order_started"),
    MES_TASK_COMPLETED("mes.task_completed", MesTaskCompletedEvent.class),
    COST_ACCOUNTING_TRIGGERED("finance.cost_accounting_triggered");

    public static final String MES_WORK_ORDER_COMPLETED_TOPIC = "mes.work_order_completed";
    public static final String MES_TASK_COMPLETED_TOPIC = "mes.task_completed";
    public static final String PRODUCTION_EVENTS_TOPIC = "production.events";

    private final String topic;
    private final Class<? extends BaseEvent> eventClass;

    EventType(String topic) {
        this(topic, BaseEvent.class);
    }

    EventType(String topic, Class<? extends BaseEvent> eventClass) {
        this.topic = topic;
        this.eventClass = eventClass;
    }

    public String getTopic() {
        return topic;
    }

    public Class<? extends BaseEvent> getEventClass() {
        return eventClass;
    }

    public static EventType fromTopic(String topic) {
        for (EventType type : values()) {
            if (type.topic.equals(topic)) return type;
        }
        throw new IllegalArgumentException("Unknown event topic: " + topic);
    }
}
