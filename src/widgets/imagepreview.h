#pragma once

#include <QImage>
#include <QLabel>

class ImagePreview : public QLabel
{
    Q_OBJECT

public:
    explicit ImagePreview(const QString &placeholder, QWidget *parent = nullptr);

    void setImage(const QImage &image);
    QImage image() const;

Q_SIGNALS:
    void activated();

protected:
    void resizeEvent(QResizeEvent *event) override;
    void mouseDoubleClickEvent(QMouseEvent *event) override;

private:
    void updatePixmap();

    QImage m_image;
    QString m_placeholder;
};
