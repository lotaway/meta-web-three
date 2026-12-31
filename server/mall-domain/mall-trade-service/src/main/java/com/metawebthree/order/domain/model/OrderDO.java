package com.metawebthree.order.domain.model;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableField;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import io.swagger.v3.oas.annotations.media.Schema;
import java.math.BigDecimal;
import java.sql.Timestamp;
import java.time.LocalDateTime;
import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;

@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
@TableName("tb_order")
@Schema(description = "订单")
public class OrderDO {
    @TableId(type = IdType.INPUT)
    private Long id;
    @TableField("member_id")
    private Long userId;
    @TableField("order_sn")
    private String orderNo;
    @TableField("order_status")
    private String orderStatus;
    @TableField("order_type_code")
    private String orderType;
    @TableField("pay_type")
    private Integer paymentType;
    private LocalDateTime paymentTime;
    private Integer deleteStatus;
    @TableField("pay_amount")
    private BigDecimal orderAmount;
    @TableField("note")
    private String orderRemark;
    private Long memberReceiveAddressId;
    private Long couponId;
    private Integer useIntegration;
    @TableField("create_time")
    private Timestamp createdAt;
    private Timestamp updatedAt;
    private Long tenantId;
    @TableField("status")
    private Integer legacyStatus;
    @TableField("order_type")
    private Integer legacyOrderType;
    private BigDecimal totalAmount;
    private BigDecimal freightAmount;
    private BigDecimal promotionAmount;
    private BigDecimal integrationAmount;
    private BigDecimal couponAmount;
    private BigDecimal discountAmount;
    private String deliveryCompany;
    private String deliverySn;
    private String deliveryPhone;
    private String receiverName;
    private String receiverPhone;
    private String receiverPostCode;
    private String receiverProvince;
    private String receiverCity;
    private String receiverRegion;
    private String receiverDetailAddress;
    @TableField("promotion_type")
    private String promotionType;
    @TableField("promotion_id")
    private Long promotionId;
    @TableField("promotion_request_key")
    private String promotionRequestKey;
    @TableField("promotion_request_hash")
    private String promotionRequestHash;

    public void setOrderStatus(String orderStatus) {
        this.orderStatus = orderStatus;
        this.legacyStatus = toLegacyStatus(orderStatus);
    }

    public static Integer toLegacyStatus(String orderStatus) {
        if (orderStatus == null) return 0;
        return switch (orderStatus) {
            case "CREATED", "PENDING_PAYMENT" -> 0;
            case "PAID" -> 1;
            case "SHIPPED" -> 2;
            case "DELIVERED", "COMPLETED" -> 3;
            case "CANCELED", "CANCELLED", "CLOSED" -> 4;
            case "FAILED", "REFUNDING", "REFUNDED" -> 5;
            default -> 0;
        };
    }

    public static Integer toLegacyOrderType(String orderType) {
        if (orderType == null) return 0;
        return switch (orderType) {
            case "PREORDER" -> 1;
            case "CUSTOM" -> 2;
            default -> 0;
        };
    }
}
