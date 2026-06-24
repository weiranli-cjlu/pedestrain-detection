#include "imagepreview.h"

#include <QMouseEvent>
#include <QResizeEvent>

ImagePreview::ImagePreview(const QString &placeholder, QWidget *parent)
    : QLabel(placeholder, parent), m_placeholder(placeholder)
{
    setAlignment(Qt::AlignCenter);
    setMinimumHeight(360);
    setCursor(Qt::PointingHandCursor);
    setToolTip("双击查看原始尺寸大图");
    setStyleSheet("border:1px solid #343c4b;background:#080a0e;");
}

void ImagePreview::setImage(const QImage &image)
{
    m_image = image;
    updatePixmap();
}

void ImagePreview::setPlaceholder(const QString &placeholder)
{
    m_placeholder = placeholder;
    if (m_image.isNull())
        updatePixmap();
}

QImage ImagePreview::image() const
{
    return m_image;
}

void ImagePreview::resizeEvent(QResizeEvent *event)
{
    QLabel::resizeEvent(event);
    updatePixmap();
}

void ImagePreview::mouseDoubleClickEvent(QMouseEvent *event)
{
    if (!m_image.isNull() && event->button() == Qt::LeftButton)
        Q_EMIT activated();
    QLabel::mouseDoubleClickEvent(event);
}

void ImagePreview::updatePixmap()
{
    if (m_image.isNull()) {
        clear();
        setText(m_placeholder);
        return;
    }

    const QSize available = contentsRect().size() - QSize(12, 12);
    if (available.width() <= 0 || available.height() <= 0) return;
    setPixmap(QPixmap::fromImage(m_image).scaled(
        available, Qt::KeepAspectRatio, Qt::SmoothTransformation));
}
